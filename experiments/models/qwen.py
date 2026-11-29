"""Qwen2.5 wrapper."""

import torch.nn as nn

from experiments.models.base_llm import BaseLLM
from experiments.models.model_utils import load_model_and_tokenizer


class QwenModel(BaseLLM):
    """Qwen2.5. Its transformer blocks are ``model.model.layers``."""

    def initialize_model(self) -> None:
        self.model, self.tokenizer = load_model_and_tokenizer(
            self.model_name, self.device, self.dtype, self.cache_dir, self.token
        )
        self.config = self.model.config
        self.n_layers = self.config.num_hidden_layers
        self.d_model = self.config.hidden_size

    def get_module_at_layer(self, layer: int) -> nn.Module:
        return self.model.model.layers[layer]
