# SPDX-License-Identifier: Apache-2.0
"""Nano GDP over scheduler-owned recurrent state."""

from __future__ import annotations

from collections.abc import Iterator

import mlx.core as mx
import pytest
from mlx_lm.models.cache import ArraysCache

from tests.stub_runner import make_state_cache
from vllm_metal.attention.context import (
    PagedAttentionContext,
    clear_context,
    set_context,
)
from vllm_metal.attention.impls.gdp import GDPPagedStateWrapper

nano_layers = pytest.importorskip("mlx_lm.models.nemochonk.layers")
nano_config = pytest.importorskip("mlx_lm.models.nemochonk.config")


@pytest.fixture
def mixer_and_pool() -> Iterator[tuple]:
    clear_context()
    mx.random.seed(84)
    args = nano_config.ModelArgs(
        hidden_size=32,
        hybrid_layer_pattern="M*",
        gdp={
            "n_qk_heads": 1,
            "n_v_heads": 1,
            "qk_head_dim": 32,
            "v_head_dim": 16,
            "conv_kernel_size": 4,
            "num_householder": 3,
        },
    )
    mixer = nano_layers.GDPAttention(args)
    mx.eval(mixer.parameters())
    pool = make_state_cache(
        num_layers=1,
        max_seqs=2,
        conv_kernel_dim=mixer.conv_kernel_size,
        conv_dim=mixer.conv_dim,
        num_v_heads=mixer.num_heads,
        value_head_dim=mixer.dv,
        key_head_dim=mixer.dk,
        dtype=mx.float32,
    )
    yield mixer, pool
    clear_context()


def _step(boundaries: list[int], slots: list[int]) -> None:
    set_context(
        PagedAttentionContext(
            slot_mapping=[0] * boundaries[-1],
            cu_seqlens=boundaries,
            state_slot_mapping=slots,
        )
    )


def test_chunked_gdp_prefill_and_decode_match_unpaged_state(mixer_and_pool) -> None:
    mixer, pool = mixer_and_pool
    reference = ArraysCache(size=2)
    wrapper = GDPPagedStateWrapper(mixer, 0, 0, pool)
    tokens = mx.random.normal((1, 13, 32))
    prefill = mixer(tokens[:, :-1], cache=reference)
    decode = mixer(tokens[:, -1:], cache=reference)
    mx.eval(prefill, decode, reference[0], reference[1])

    outputs = []
    for start, end in ((0, 5), (5, 12), (12, 13)):
        _step([0, end - start], [1])
        y = wrapper(tokens[:, start:end])
        mx.eval(y)
        outputs.append(y)

    assert mx.allclose(
        mx.concatenate(outputs, axis=1),
        mx.concatenate([prefill, decode], axis=1),
        atol=1e-5,
    )
    assert mx.array_equal(pool.conv_states[0][1], reference[0][0])
    assert mx.allclose(pool.recurrent_states[0][1], reference[1][0], atol=1e-6)


def test_recycled_gdp_slot_is_clear_without_resetting_peer(mixer_and_pool) -> None:
    mixer, pool = mixer_and_pool
    wrapper = GDPPagedStateWrapper(mixer, 0, 0, pool)
    abandoned = mx.random.normal((1, 5, 32))
    peer = mx.random.normal((1, 4, 32))
    replacement = mx.random.normal((1, 3, 32))
    peer_next = mx.random.normal((1, 1, 32))
    peer_cache = ArraysCache(size=2)
    peer_prefill = mixer(peer, cache=peer_cache)
    peer_decode = mixer(peer_next, cache=peer_cache)
    replacement_prefill = mixer(replacement, cache=ArraysCache(size=2))
    mx.eval(peer_prefill, peer_decode, replacement_prefill)

    _step([0, 5, 9], [1, 0])
    first = wrapper(mx.concatenate([abandoned, peer], axis=1))
    mx.eval(first)
    assert mx.allclose(first[:, 5:], peer_prefill, atol=1e-5)
    assert mx.any(pool.recurrent_states[0][1] != 0)

    pool.zero_slots([1], [0])
    _step([0, 1, 4], [0, 1])
    next_step = wrapper(mx.concatenate([peer_next, replacement], axis=1))
    mx.eval(next_step)
    assert mx.allclose(next_step[:, :1], peer_decode, atol=1e-5)
    assert mx.allclose(next_step[:, 1:], replacement_prefill, atol=1e-5)
