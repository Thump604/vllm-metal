# SPDX-License-Identifier: Apache-2.0
"""NemoChonk's GDP recurrence and token-indexed sparse attention."""

from collections.abc import Mapping
from typing import Any

import torch
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

from vllm_metal.attention.impls.gdp import GDPPagedStateWrapper, is_gdp_attention
from vllm_metal.attention.runtime.hybrid_plan import (
    ATTENTION_LAYER,
    STATE_LAYER,
    HybridLayerPlan,
    HybridRuntimePlan,
    RecurrentStateGeometry,
    StateFamilySpec,
    StateKindPlan,
    StateKindSpec,
)
from vllm_metal.patches.nemochonk_config import nemochonk_blocks, nemochonk_state_shapes

NEMOCHONK_MODEL_TYPES = frozenset({"nemochonk"})
NEMOCHONK_FAMILY = StateFamilySpec(label="nemochonk", supports_prefix_caching=False)
GDP_STATE_KIND = StateKindSpec(
    wrapper_cls=GDPPagedStateWrapper,
    is_state_module=is_gdp_attention,
    mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    layer_name="linear_attn",
)


def build_nemochonk_hybrid_plan(
    model_args: Mapping[str, Any],
    num_layers: int,
    state_dtypes: tuple[torch.dtype, ...],
) -> HybridRuntimePlan:
    blocks = nemochonk_blocks(model_args["hybrid_layer_pattern"])
    if len(blocks) != num_layers:
        raise ValueError(
            f"NemoChonk has {len(blocks)} blocks, but loaded {num_layers} layers."
        )
    layers = HybridLayerPlan(
        tuple(
            STATE_LAYER if block.startswith("M") else ATTENTION_LAYER
            for block in blocks
        )
    )
    if not layers.state_indices or not layers.attention_indices:
        raise ValueError("NemoChonk requires both GDP and DSA layers.")
    (tail, conv), (heads, value, key) = nemochonk_state_shapes(
        model_args.get("gdp", {})
    )
    width = model_args.get("dsa", {}).get("head_dim", 128)
    if type(width) is not int or width <= 0:
        raise ValueError("NemoChonk DSA head_dim must be a positive integer.")
    return HybridRuntimePlan(
        layers=layers,
        family=NEMOCHONK_FAMILY,
        state_kinds=(
            StateKindPlan(
                spec=GDP_STATE_KIND,
                layer_indices=layers.state_indices,
                geometry=RecurrentStateGeometry(tail + 1, conv, heads, value, key),
                state_dtypes=(state_dtypes[0], torch.float32),
            ),
        ),
        dsa_index_head_dim=width,
    )
