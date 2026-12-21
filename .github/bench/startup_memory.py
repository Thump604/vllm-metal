import argparse
from dataclasses import replace
import json
import platform
from types import SimpleNamespace

import mlx.core as mx
from mlx_lm.models import qwen3

from tests.stub_runner import make_stub_runner
from tests.test_dflash import _config, _target_config
from vllm_metal.v1.spec_decode import SpeculativeDecodeController
from vllm_metal.v1.spec_decode.block_draft_proposer import BlockDraftProposer
from vllm_metal.v1.spec_decode.dflash import DFlashModel, dflash_spec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("base", "candidate"))
    parser.add_argument("--fixture-cpu", action="store_true")
    args = parser.parse_args()

    if not args.fixture_cpu and not mx.metal.is_available():
        raise RuntimeError("This startup comparison requires Metal hardware")
    mx.set_default_device(mx.cpu if args.fixture_cpu else mx.gpu)
    mx.random.seed(123)

    rows = 64 if args.fixture_cpu else 1536
    config = _config()
    if not args.fixture_cpu:
        config = replace(
            config, hidden_size=512, intermediate_size=2048,
            num_target_layers=8, target_layer_ids=(7, 0, 4),
            num_attention_heads=8, num_key_value_heads=2, head_dim=64,
            vocab_size=4096, mask_token_id=4095, max_position_embeddings=2048,
        )
    target = qwen3.Model(qwen3.ModelArgs.from_dict(_target_config(config)))
    draft = DFlashModel(config)
    target.set_dtype(mx.float16)
    draft.set_dtype(mx.float16)
    mx.eval(target.parameters(), draft.parameters())

    spec = dflash_spec(draft, embed=target.model.embed_tokens, project=target.lm_head)
    proposer = BlockDraftProposer(
        spec, num_draft_tokens=3, controller=SpeculativeDecodeController()
    )
    runner = make_stub_runner(
        model=target,
        _is_vlm=False,
        _selective_logits_supported=True,
        _multimodal_adapter=None,
        _is_pooling=False,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=rows, max_num_seqs=1),
        model_config=SimpleNamespace(max_model_len=config.max_position_embeddings),
    )
    runner.vllm_config.speculative_config = SimpleNamespace(num_speculative_tokens=3)
    runner._drafter = proposer
    runner._aux_capture = proposer.target_capture(target)
    target_calls = []
    target_forward = runner._target_forward

    def counted_forward(tokens, **kwargs):
        target_calls.append(list(tokens.shape))
        return target_forward(tokens, **kwargs)

    runner._target_forward = counted_forward
    mx.synchronize()
    mx.clear_cache()
    active_before = mx.get_active_memory()
    mx.reset_peak_memory()

    runtime_overhead = runner.profile_run()
    mx.synchronize()
    peak = mx.get_peak_memory()
    cache = mx.get_cache_memory()
    active_after = mx.get_active_memory()

    assert target_calls == [[1, rows]] * (2 if args.arm == "base" else 1)
    assert runtime_overhead == cache, (runtime_overhead, cache)
    assert args.fixture_cpu or peak > active_before > 0, (peak, active_before)
    device = mx.device_info()
    print(json.dumps({
        "arm": args.arm, "os": platform.mac_ver()[0], "arch": platform.machine(),
        "mlx": mx.__version__, "device": device.get("device_name"),
        "metal": not args.fixture_cpu, "batch_tokens": rows, "target_calls": len(target_calls),
        "active_before_bytes": active_before, "peak_active_bytes": peak,
        "peak_increment_bytes": peak - active_before,
        "retained_profile_bytes": cache, "active_after_bytes": active_after,
    }))


if __name__ == "__main__":
    main()
