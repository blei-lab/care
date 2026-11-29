"""Ministral 3 wrapper."""

import torch.nn as nn

from experiments.models.base_llm import BaseLLM
from experiments.models.model_utils import load_model_and_tokenizer


class MinistralModel(BaseLLM):
    """Ministral 3. The checkpoint is a vision-language model; the transformer blocks of its text
    decoder are ``model.model.language_model.layers``."""

    def initialize_model(self) -> None:
        self.model, self.tokenizer = load_model_and_tokenizer(
            self.model_name, self.device, self.dtype, self.cache_dir, self.token
        )
        self.config = self.model.config
        self.n_layers = self.config.text_config.num_hidden_layers
        self.d_model = self.config.text_config.hidden_size

    def get_module_at_layer(self, layer: int) -> nn.Module:
        return self.model.model.language_model.layers[layer]
