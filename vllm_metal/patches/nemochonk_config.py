# SPDX-License-Identifier: Apache-2.0

import re

from transformers import PretrainedConfig


class NemoChonkConfig(PretrainedConfig):
    model_type = "nemochonk"

    def __init__(self, hybrid_layer_pattern: str = "", **kwargs):
        super().__init__(**kwargs)
        blocks = re.findall(r"[M*][-E]?", hybrid_layer_pattern)
        if "".join(blocks) != hybrid_layer_pattern:
            raise ValueError(
                f"Invalid NemoChonk layer pattern: {hybrid_layer_pattern!r}"
            )
        self.hybrid_layer_pattern = hybrid_layer_pattern
        if blocks:
            self.num_hidden_layers = len(blocks)
            self.layers_block_type = [
                "mamba" if block.startswith("M") else "attention" for block in blocks
            ]
