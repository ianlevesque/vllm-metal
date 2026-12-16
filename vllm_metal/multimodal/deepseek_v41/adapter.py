# SPDX-License-Identifier: Apache-2.0
"""Multimodal runtime adapter for DeepSeek-V4.1 (ViT + 3x3 Aligner + Text)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import torch
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItem

from vllm_metal.multimodal.feature_spec import (
    MultiModalFeatureSpec,
    PlaceholderRange,
)
from vllm_metal.tensor_bridge import torch_to_mlx


@dataclass(frozen=True)
class DeepseekV41VisionEncodeResult:
    """Single-image vision encoder output for packed runner splicing."""

    hidden_states: mx.array
    deepstack_visual_embeds: None = None


class DeepseekV41MultimodalAdapter:
    """Drive DeepSeek-V4.1's 32-layer BF16 ViT, 3x3 Aligner, and text backbone."""

    forward_ready: bool = True
    requires_explicit_positions: bool = False
    supplies_segment_positions: bool = False
    text_path_selective_logits_ok: bool = True

    def __init__(self, model: Any) -> None:
        self._model = model

    @property
    def _backbone(self) -> Any:
        # Resolve dynamically so runtime.patch_model() swaps take effect even
        # when the adapter is constructed before KV cache patching.
        return self._model.model

    @classmethod
    def from_loaded_model(cls, model: Any) -> DeepseekV41MultimodalAdapter:
        args = getattr(model, "args", None)
        if not getattr(args, "has_vision", False) or not (
            hasattr(model, "vision") and hasattr(model, "aligner")
        ):
            raise ValueError(
                "DeepSeek-V4.1 multimodal adapter requires loaded `vision` and "
                "`aligner` towers on the model."
            )
        return cls(model)

    def text_model(self) -> Any:
        return self._model

    def embed_tokens(self, input_ids: mx.array) -> mx.array:
        return self._backbone.embed_tokens(input_ids)

    def encode_multimodal(
        self, features: list[MultiModalFeatureSpec]
    ) -> list[DeepseekV41VisionEncodeResult]:
        outputs: list[DeepseekV41VisionEncodeResult] = []
        for feature in features:
            if feature.modality != "image":
                raise NotImplementedError(
                    f"Feature {feature.identifier!r}: DeepSeek-V4.1 only supports "
                    f"image inputs; got modality={feature.modality!r}."
                )
            if feature.data is None:
                raise ValueError(
                    f"Feature {feature.identifier!r}: feature.data is required "
                    "for vision encoding."
                )

            hidden_states = self._encode_image(feature.data)
            expected = feature.mm_position.get_num_embeds()
            if int(hidden_states.shape[0]) != expected:
                raise ValueError(
                    f"Feature {feature.identifier!r}: vision tower produced "
                    f"{int(hidden_states.shape[0])} rows for {expected} "
                    "placeholder embeddings; processor and encoder disagree."
                )
            outputs.append(DeepseekV41VisionEncodeResult(hidden_states=hidden_states))
        return outputs

    def _encode_image(self, data: MultiModalKwargsItem) -> mx.array:
        if "image_embeds" in data:
            return self._as_mlx(data["image_embeds"].data)

        patches_raw = self._as_mlx(self._feature_value(data, "patches"))
        vit_grid = self._as_int_list(self._feature_value(data, "vit_grid"))
        if len(vit_grid) != 2:
            raise ValueError(f"Expected 2 elements in vit_grid, got {vit_grid!r}")
        vit_h, vit_w = vit_grid[0], vit_grid[1]
        if vit_h <= 0 or vit_w <= 0:
            raise ValueError(f"Non-positive vit_grid {(vit_h, vit_w)}")

        types = self._as_int_list(self._feature_value(data, "types"))
        n_patches = vit_h * vit_w
        if patches_raw.dtype == mx.uint8:
            patches = ((patches_raw.astype(mx.float32) / 255.0 - 0.5) / 0.5).reshape(
                n_patches, -1
            ).astype(mx.bfloat16)
        else:
            patches = patches_raw.reshape(n_patches, -1).astype(mx.bfloat16)
        aligned = self._model.encode_image(patches, (vit_h, vit_w))
        return self._model.build_image_span(aligned, types)

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[mx.array, int]:
        for feature in mm_features:
            if feature.modality != "image":
                raise NotImplementedError(
                    f"Feature {feature.identifier!r}: DeepSeek-V4.1 only supports "
                    f"image inputs; got modality={feature.modality!r}."
                )
        seq_len = len(input_tokens)
        if seq_len == 0:
            return mx.zeros((3, 1, 0), dtype=mx.int32), 0
        positions = mx.arange(seq_len, dtype=mx.int32)
        return mx.broadcast_to(positions[None, None, :], (3, 1, seq_len)), 0

    def call_lm(
        self,
        input_ids: mx.array,
        inputs_embeds: mx.array,
        cache: list[Any],
        position_ids: mx.array,
        *,
        visual_pos_masks: Any | None = None,
        deepstack_visual_embeds: Any | None = None,
    ) -> Any:
        del position_ids, visual_pos_masks
        self._check_deepstack(deepstack_visual_embeds)
        return self._model(input_ids, cache=cache, inputs_embeds=inputs_embeds)

    def call_lm_hidden_states(
        self,
        input_ids: mx.array,
        inputs_embeds: mx.array,
        cache: list[Any],
        position_ids: mx.array,
        *,
        visual_pos_masks: Any | None = None,
        deepstack_visual_embeds: Any | None = None,
    ) -> mx.array:
        del position_ids, visual_pos_masks
        self._check_deepstack(deepstack_visual_embeds)
        return self._backbone(input_ids, cache=cache, inputs_embeds=inputs_embeds)

    def profile_features(self) -> list[MultiModalFeatureSpec]:
        """Build one synthetic image matching the model's max vision grid."""
        vision = self._model.vision
        aligner = self._model.aligner
        patch_size = int(getattr(vision, "patch_size", 14))
        ratio = int(getattr(aligner, "ratio", 3))
        vision_cfg = getattr(self._model.args, "vision_config", None) or {}
        raw_max_tokens = (
            vision_cfg.get("max_image_tokens")
            if isinstance(vision_cfg, dict)
            else getattr(vision_cfg, "max_image_tokens", None)
        )
        max_tokens = int(
            raw_max_tokens or getattr(self._model.args, "vision_max_n_token", 0) or 1024
        )
        side = max(1, int(math.sqrt(max(max_tokens - 2, 1))))
        while side * (side + 1) + 2 > max_tokens and side > 1:
            side -= 1
        llm_h, llm_w = side, side
        vit_h, vit_w = llm_h * ratio, llm_w * ratio
        n_patches = vit_h * vit_w
        span_types: list[int] = [0]
        for _ in range(llm_h):
            span_types.extend([1] * llm_w)
            span_types.append(2)
        span_types.append(3)

        batched_cpu = MultiModalFieldConfig.batched("image", keep_on_cpu=True)
        patches_tensor = torch.zeros(
            (n_patches, 3, patch_size, patch_size), dtype=torch.bfloat16
        )
        vit_elem = batched_cpu.build_elems(
            "vit_grid", torch.tensor([[vit_h, vit_w]], dtype=torch.int64)
        )[0]
        llm_elem = batched_cpu.build_elems(
            "llm_grid", torch.tensor([[llm_h, llm_w]], dtype=torch.int64)
        )[0]
        patches_elem = MultiModalFieldConfig.flat_from_sizes(
            "image", torch.tensor([n_patches], dtype=torch.int64)
        ).build_elems("patches", patches_tensor)[0]
        types_elem = MultiModalFieldConfig.flat_from_sizes(
            "image", torch.tensor([len(span_types)], dtype=torch.int64), keep_on_cpu=True
        ).build_elems("types", torch.tensor(span_types, dtype=torch.int64))[0]
        item = MultiModalKwargsItem(
            {
                "patches": patches_elem,
                "vit_grid": vit_elem,
                "llm_grid": llm_elem,
                "types": types_elem,
            }
        )
        return [
            MultiModalFeatureSpec(
                data=item,
                modality="image",
                identifier="deepseek-v41-profile-image",
                mm_position=PlaceholderRange(offset=0, length=len(span_types)),
            )
        ]

    @staticmethod
    def _check_deepstack(deepstack_visual_embeds: Any | None) -> None:
        if deepstack_visual_embeds is not None:
            raise RuntimeError(
                "DeepSeek-V4.1 does not expose deepstack visual residuals."
            )

    @staticmethod
    def _as_mlx(value: Any) -> mx.array:
        if isinstance(value, torch.Tensor):
            return torch_to_mlx(value, copy=True)
        return value if isinstance(value, mx.array) else mx.array(value)

    @staticmethod
    def _as_int_list(value: Any) -> list[int]:
        if isinstance(value, (torch.Tensor, mx.array)):
            return [int(v) for v in value.reshape(-1).tolist()]
        if hasattr(value, "tolist"):
            raw = value.tolist()
            if isinstance(raw, list) and raw and isinstance(raw[0], list):
                return [int(v) for row in raw for v in row]
            return [int(v) for v in raw]
        return [int(v) for v in value]

    @staticmethod
    def _feature_value(data: MultiModalKwargsItem, key: str) -> Any:
        if key not in data:
            raise ValueError(f"multimodal feature is missing {key!r}")
        return data[key].data
