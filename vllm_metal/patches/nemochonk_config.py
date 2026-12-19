# SPDX-License-Identifier: Apache-2.0

import re

from transformers import PretrainedConfig


def nemochonk_blocks(pattern: str) -> list[str]:
    blocks = re.findall(r"[M*][-E]?", pattern)
    if "".join(blocks) != pattern:
        raise ValueError(f"Invalid NemoChonk layer pattern: {pattern!r}")
    return blocks


def nemochonk_state_shapes(gdp):
    heads = gdp.get("n_qk_heads", 24)
    key_dim = gdp.get("qk_head_dim", 128)
    value_dim = gdp.get("v_head_dim", 64)
    reflections = gdp.get("num_householder", 3)
    conv_dim = heads * (key_dim + reflections * (key_dim + value_dim))
    return (gdp.get("conv_kernel_size", 4) - 1, conv_dim), (heads, value_dim, key_dim)


class NemoChonkConfig(PretrainedConfig):
    model_type = "nemochonk"

    def __init__(self, hybrid_layer_pattern: str = "", **kwargs):
        quantization = kwargs.get("quantization") or {}
        if (
            quantization.get("mode") == "mxfp4"
            and kwargs.get("dtype") is None
            and kwargs.get("torch_dtype") is None
        ):
            kwargs["dtype"] = "bfloat16"
        super().__init__(**kwargs)
        blocks = nemochonk_blocks(hybrid_layer_pattern)
        self.hybrid_layer_pattern = hybrid_layer_pattern
        if blocks:
            self.num_hidden_layers = len(blocks)
            self.layers_block_type = [
                "mamba" if block.startswith("M") else "attention" for block in blocks
            ]
