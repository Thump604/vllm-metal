# SPDX-License-Identifier: Apache-2.0
"""Nano GDP over scheduler-owned recurrent state rows."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from vllm_metal.attention.caches.state_cache import (
    PagedStateCache,
    StateSlotArraysCache,
)
from vllm_metal.attention.context import get_context


def is_gdp_attention(module: nn.Module) -> bool:
    return hasattr(module, "conv1d") and hasattr(module, "num_householder")


class GDPPagedStateWrapper(nn.Module):
    """Run the MLX-LM GDP mixer once per packed request segment."""

    def __init__(
        self,
        inner: nn.Module,
        layer_idx: int,
        cache_idx: int,
        state_cache: PagedStateCache,
    ) -> None:
        super().__init__()
        state_cache.require_mixer_dtype(inner.conv1d.weight.dtype, layer_idx=layer_idx)
        object.__setattr__(self, "_inner", inner)
        self.rebind_state_cache(state_cache, cache_idx=cache_idx)

    def rebind_state_cache(
        self, state_cache: PagedStateCache, *, cache_idx: int
    ) -> None:
        object.__setattr__(self, "_state_cache", state_cache)
        object.__setattr__(self, "_cache_idx", cache_idx)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: object | None = None,
    ) -> mx.array:
        ctx = get_context()
        if ctx is None:
            return self._inner(x, mask=mask, cache=cache)

        boundaries = ctx.cu_seqlens
        if boundaries is None or len(boundaries) < 2:
            raise RuntimeError("GDP wrapper requires cu_seqlens in context")
        slots = self._state_cache.step_slot_ids(
            ctx, self._cache_idx, len(boundaries) - 1
        )
        outputs = []
        for idx, slot in enumerate(slots):
            state = StateSlotArraysCache(
                self._state_cache, self._cache_idx, mx.array([slot], dtype=mx.int32)
            )
            outputs.append(
                self._inner(x[:, boundaries[idx] : boundaries[idx + 1]], cache=state)
            )
            state.flush()
        return mx.concatenate(outputs, axis=1)
