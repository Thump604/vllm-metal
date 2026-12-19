# SPDX-License-Identifier: Apache-2.0
"""Nano's DSA keeps attention and indexer histories under the same block table."""

from itertools import pairwise

import mlx.core as mx
import pytest
import torch
from mlx_lm.models.cache import CacheList, KVCache
from vllm.config import VllmConfig
from vllm.v1.attention.backends.utils import record_kv_cache_layout
from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import KVCacheGroup

from vllm_metal.attention.caches.kv_cache import MetalPagedKVCache
from vllm_metal.attention.caches.placement import KV_CACHE_LAYOUT
from vllm_metal.attention.caches.storage import KVCacheStorage
from vllm_metal.attention.context import clear_context, prepare_grouped
from vllm_metal.attention.impls.dsa import (
    DSAAttentionSpec,
    DSAPagedAttentionWrapper,
    dsa_index_views,
)


def test_dsa_paged_matches_reference_across_sparse_boundary_and_block_reuse():
    nano = pytest.importorskip("mlx_lm.models.nemochonk")
    layers = pytest.importorskip("mlx_lm.models.nemochonk.layers")
    mx.random.seed(17)
    args = nano.ModelArgs(
        hidden_size=64,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        hybrid_layer_pattern="M-*-",
        dsa={"n_heads": 2, "head_dim": 32, "topk": 2048},
    )
    inner = layers.DSAAttention(args)
    size = 64
    name = "layers.1.self_attn"
    spec = DSAAttentionSpec(
        block_size=size,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.float32,
        index_head_dim=32,
    )
    config = VllmConfig()
    record_kv_cache_layout(config.cache_config, KV_CACHE_LAYOUT)
    groups = [KVCacheGroup.from_layers({name: FullAttentionManager.layer_config(spec)})]
    allocation = get_kv_cache_config_from_groups(config, groups, num_blocks=36)
    allocation.kv_cache_layout = config.cache_config.kv_cache_layout
    storage = KVCacheStorage(allocation)
    kv = MetalPagedKVCache.from_upstream(storage, [name], dtype=mx.float32)
    wrapped = DSAPagedAttentionWrapper(inner, 0, kv, dsa_index_views(storage, [name]))
    tokens = mx.random.normal((1, 2052, 64))
    blocks = list(reversed(range(1, 34)))

    def step(x, offset, pages):
        prepare_grouped([], [([pages], x.shape[1], offset)], [size])
        try:
            result = wrapped(x)
            mx.eval(result)
            return result
        finally:
            clear_context()

    ref = CacheList(KVCache(), KVCache())
    for a, b in pairwise((0, 1024, 2048, 2051, 2052)):
        x = tokens[:, a:b]
        mask = mx.arange(b)[None, :] <= mx.arange(a, b)[:, None]
        baseline = inner(x, mask=mask, cache=ref)
        actual = step(x, a, blocks)
        assert mx.allclose(actual, baseline, atol=3e-4, rtol=3e-4).item()

    fresh = mx.random.normal((1, 3, 64))
    expected = inner(fresh, mask=mx.tril(mx.ones((3, 3), dtype=mx.bool_)))
    assert mx.allclose(step(fresh, 0, blocks), expected, atol=3e-4, rtol=3e-4).item()
