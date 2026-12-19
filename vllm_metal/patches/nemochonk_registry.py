# SPDX-License-Identifier: Apache-2.0

import torch
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateCopyFuncCalculator
from vllm.model_executor.models.llama import LlamaForCausalLM

from vllm_metal.patches.nemochonk_config import nemochonk_state_shapes


class NemoChonkForCausalLM(LlamaForCausalLM):
    """Expose NemoChonk scheduler metadata; MLX-LM executes the model."""

    is_hybrid = True
    has_inner_state = True

    def __init__(self, *, vllm_config, prefix=""):
        raise NotImplementedError("NemoChonk requires the Metal MLX model runner")

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config):
        config = vllm_config.model_config.hf_text_config
        return nemochonk_state_shapes(config.gdp)

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config):
        return vllm_config.model_config.dtype, torch.float32

    @classmethod
    def get_mamba_state_copy_func(cls):
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()
