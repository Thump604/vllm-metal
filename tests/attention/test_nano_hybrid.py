# SPDX-License-Identifier: Apache-2.0
"""Tiny Nano mixed-layer parity and request teardown on Metal."""

import json
from dataclasses import asdict
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest
import torch
from mlx.utils import tree_flatten
from mlx_lm.utils import load_model
from vllm.v1.core.kv_cache_planning import (
    get_kv_cache_config_from_groups,
    get_kv_cache_groups,
)

from tests.stub_runner import _grouping_config, make_cache_config, make_stub_runner
from vllm_metal.attention.context import clear_context, get_context, prepare_grouped
from vllm_metal.attention.impls.dsa import DSAAttentionSpec
from vllm_metal.attention.runtime.factory import build_hybrid_runtime_plan
from vllm_metal.attention.runtime.hybrid import HybridPagedAttentionRuntime


@pytest.mark.parametrize("size", [64, 128])
def test_nano_packed_prefill_sparse_decode_and_aborted_request_reuse(tmp_path, size):
    nano = pytest.importorskip("mlx_lm.models.nemochonk")
    mx.random.seed(13)
    args = nano.ModelArgs(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        hybrid_layer_pattern="M-*E",
        gdp={
            "n_qk_heads": 1,
            "n_v_heads": 1,
            "qk_head_dim": 32,
            "v_head_dim": 16,
            "conv_kernel_size": 4,
            "num_householder": 3,
        },
        dsa={"topk": 2048, "n_heads": 2, "head_dim": 32},
        moe={
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "expert_hidden_dim": 64,
            "expert_latent_dim": 32,
        },
    )
    reference = nano.Model(args)
    quant = {"mode": "mxfp4", "group_size": 32, "bits": 4}
    nn.quantize(
        reference, **quant, class_predicate=lambda name, layer: ".switch_mlp." in name
    )
    (tmp_path / "config.json").write_text(
        json.dumps(
            asdict(args)
            | {
                "architectures": ["NemoChonkForCausalLM"],
                "quantization": quant,
                "quantization_config": quant,
            }
        )
    )
    mx.save_safetensors(
        tmp_path / "model.safetensors", dict(tree_flatten(reference.parameters()))
    )
    model, _ = load_model(tmp_path)
    assert model.layers[1].mlp.switch_mlp.w1.mode == "mxfp4"
    plan = build_hybrid_runtime_plan(
        asdict(args), len(model.layers), (torch.float32, torch.float32)
    )
    runtime = HybridPagedAttentionRuntime(hybrid_plan=plan, dtype=mx.float32)
    runner = make_stub_runner(
        model_args=asdict(args),
        is_hybrid=True,
        hybrid_runtime_plan=plan,
        num_layers=len(model.layers),
        num_kv_heads=1,
        head_dim=64,
        kv_cache_dtype=mx.float32,
        cache_config=make_cache_config(block_size=size, mamba_block_size=4096),
        model_config=SimpleNamespace(
            is_hybrid=True, max_model_len=4096, runner_type="generate"
        ),
    )
    layers = runner.get_kv_cache_layer_configs()
    assert isinstance(layers["layers.1.self_attn"].spec, DSAAttentionSpec)
    config = _grouping_config(size, 48)
    groups = get_kv_cache_groups(config, layers)
    allocation = get_kv_cache_config_from_groups(config, groups, num_blocks=48)
    allocation.kv_cache_layout = "LBNHC"
    runtime.initialize_from_config(allocation)
    assert runtime.patch_model(model) == 2

    original_pages = list(reversed(range(1, 34)))
    pages = {"long": original_pages, "peer": [34], "next": original_pages}
    slots = {"long": 36, "peer": 37, "next": 36}
    offsets = dict.fromkeys(pages, 0)
    caches = {req: reference.make_cache() for req in pages}

    def step(*requests):
        expected = [reference(tokens, cache=caches[req]) for req, tokens in requests]
        prepare_grouped(
            [],
            [([pages[req]], tokens.shape[1], offsets[req]) for req, tokens in requests],
            [size],
        )
        try:
            ctx = get_context()
            assert ctx is not None
            runtime.populate_step_context(
                req_ids=[req for req, _ in requests],
                ctx=ctx,
                state_block_ids=[[[slots[req]]] for req, _ in requests],
                step_positions=[
                    (offsets[req], tokens.shape[1]) for req, tokens in requests
                ],
            )
            packed = mx.concatenate([tokens for _, tokens in requests], axis=1)
            logits = model(packed, cache=runtime.packed_model_caches())
            outputs = [logits]
            runtime.extend_forward_eval_outputs(outputs)
            mx.eval(*outputs, *expected)
        finally:
            clear_context()
        row = 0
        for (req, tokens), baseline in zip(requests, expected, strict=True):
            count = tokens.shape[1]
            assert mx.allclose(
                logits[:, row : row + count], baseline, atol=4e-4, rtol=4e-4
            ).item()
            row += count
            offsets[req] += count

    tokens = mx.random.randint(0, 64, shape=(1, 2052))
    step(("long", tokens[:, :1024]))
    step(("long", tokens[:, 1024:2048]), ("peer", mx.array([[6, 2, 4]])))
    step(("long", tokens[:, 2048:2051]), ("peer", mx.array([[10]])))
    step(("long", tokens[:, 2051:]))
    runtime.release_requests({"long"})
    runtime.materialize_pending_state()
    step(("next", mx.array([[31, 35, 47]])), ("peer", mx.array([[11]])))
