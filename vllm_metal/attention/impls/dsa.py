# SPDX-License-Identifier: Apache-2.0
"""Nano DSA using scheduler-owned attention and indexer pages."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import mlx.core as mx
import mlx.nn as nn
import torch
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.kv_cache_interface import AttentionSpec

from vllm_metal.attention.caches.kv_cache import MetalPagedKVCache
from vllm_metal.attention.caches.storage import (
    CacheViews,
    KVCacheStorage,
    gather_cache_coords,
)
from vllm_metal.attention.context import get_context
from vllm_metal.metal import get_ops


@dataclass(frozen=True, kw_only=True)
class DSAAttentionSpec(AttentionSpec):
    """Reserve one indexer key per token after each page's K/V."""

    index_head_dim: int

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.page_size_padded is None:
            index_bytes = (
                self.block_size * self.index_head_dim * get_dtype_size(self.dtype)
            )
            object.__setattr__(
                self, "page_size_padded", self.unpadded_page_size_bytes + index_bytes
            )


def dsa_index_views(storage: KVCacheStorage, names: list[str]) -> CacheViews:
    views = []
    for name in names:
        spec = storage.specs[name]
        assert isinstance(spec, DSAAttentionSpec)
        pages = storage.tensors[name]
        width = spec.index_head_dim
        prefix = spec.unpadded_page_size_bytes // pages.element_size()
        views.append(
            torch.as_strided(
                pages,
                (pages.shape[0], spec.block_size, width),
                (pages.stride(0), width, 1),
                pages.storage_offset() + prefix,
            )
        )
    return storage.views(views)


@dataclass
class _TokenPositions:
    slots: mx.array
    blocks: mx.array
    rows: mx.array

    def gather(self, views: CacheViews, layer: int) -> mx.array:
        stride = views.descriptors[layer][2][0]
        return gather_cache_coords(views[layer], self.blocks, self.rows, stride)


@dataclass
class _DSARequestKV:
    cache: MetalPagedKVCache
    layer: int
    positions: _TokenPositions

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array]:
        layer, cache = self.layer, self.cache
        updated = get_ops().reshape_and_cache(
            keys[0].swapaxes(0, 1).astype(cache.dtype),
            values[0].swapaxes(0, 1).astype(cache.dtype),
            cache.key_caches[layer],
            cache.value_caches[layer],
            self.positions.slots.astype(mx.int64),
        )
        cache.replace_layer_cache(layer, *updated)
        key = self.positions.gather(cache.key_caches, layer)
        value = self.positions.gather(cache.value_caches, layer)
        return key.swapaxes(0, 1)[None].astype(keys.dtype), value.swapaxes(0, 1)[
            None
        ].astype(values.dtype)


@dataclass
class _DSARequestIndexer:
    views: CacheViews
    layer: int
    positions: _TokenPositions
    keys: mx.array | None = None
    values: mx.array | None = None

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array]:
        rows = self.views[self.layer]
        self.views[self.layer] = get_ops().gdn_state_scatter(
            rows, keys[0, 0].astype(rows.dtype), self.positions.slots, paged=True
        )
        self.keys = self.positions.gather(self.views, self.layer)[None, None].astype(
            keys.dtype
        )
        return self.keys, self.keys


class DSAPagedAttentionWrapper(nn.Module):
    """Preserve MLX-LM DSA math and rebuild masks at request boundaries."""

    def __init__(
        self, inner: nn.Module, layer: int, kv: MetalPagedKVCache, index: CacheViews
    ) -> None:
        super().__init__()
        object.__setattr__(self, "_inner", inner)
        self.rebind_cache(kv, index, layer=layer)

    def rebind_cache(
        self, kv: MetalPagedKVCache, index: CacheViews, *, layer: int
    ) -> None:
        object.__setattr__(self, "_kv", kv)
        object.__setattr__(self, "_index", index)
        object.__setattr__(self, "_layer", layer)

    def __call__(
        self, x: mx.array, mask: mx.array | None = None, cache: object | None = None
    ) -> mx.array:
        ctx = get_context()
        if ctx is None:
            return self._inner(x, mask=mask, cache=cache)
        boundaries = ctx.cu_seqlens
        if boundaries is None:
            raise RuntimeError("DSA requires packed request boundaries")
        layer = self._layer
        if ctx.kv_groups is None:
            raise RuntimeError("DSA requires grouped scheduler KV data")
        group = ctx.kv_groups[self._kv.group_index_for_layer(layer)]
        outputs = []
        for i, (start, end) in enumerate(pairwise(boundaries)):
            length = ctx.context_lens[i]
            logical = mx.arange(length, dtype=mx.int32)
            table = mx.array(group.block_tables[i], dtype=mx.int32)
            positions = _TokenPositions(
                slots=mx.array(group.slot_mapping[start:end], dtype=mx.int32),
                blocks=table[logical // group.block_size],
                rows=logical % group.block_size,
            )
            request_caches = (
                _DSARequestKV(self._kv, layer, positions),
                _DSARequestIndexer(self._index, layer, positions),
            )
            causal = logical[None, :] <= logical[length - (end - start) :, None]
            outputs.append(
                self._inner(x[:, start:end], mask=causal, cache=request_caches)
            )
        return mx.concatenate(outputs, axis=1)
