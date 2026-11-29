"""Extraction of residual-stream activations from a language model."""

from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from experiments.extraction import cache
from experiments.schema.experiment import ExtractionConfig

# Every prompt is padded on the right, or truncated, to this many tokens.
PROMPT_TOKENS = 1000


class ActivationExtractor:
    """Extracts the activation of the last prompt token at one layer."""

    def __init__(self, model, tokenizer, config: ExtractionConfig, is_instruction_tuned: bool = False):
        """``model`` and ``tokenizer`` are the Hugging Face objects.

        If ``is_instruction_tuned``, each prompt is wrapped in the tokenizer's chat template as a
        user turn followed by the start of the model's turn.
        """
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.is_instruction_tuned = is_instruction_tuned

    def _last_token_activations(self, texts: List[str], layer: int) -> torch.Tensor:
        """Activations [batch, d_model] at ``layer`` of the last token of each text."""
        if self.is_instruction_tuned:
            texts = [
                self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
                )
                for text in texts
            ]
        tokens = self.tokenizer(
            texts, padding="max_length", truncation=True, max_length=PROMPT_TOKENS, return_tensors="pt"
        )
        input_ids = tokens["input_ids"].to(self.model.device)
        attention_mask = tokens["attention_mask"].to(self.model.device)
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, use_cache=False
            )
        # hidden_states[0] is the output of the embedding and hidden_states[l] that of block l - 1.
        hidden_states = outputs.hidden_states[layer]
        last_token = attention_mask.sum(dim=1) - 1
        return hidden_states[torch.arange(len(last_token), device=last_token.device), last_token].cpu()

    def extract_dataset(
        self,
        dataset,
        layer: int,
        model_name: str,
        dataset_name: str,
        split: str,
        dataset_config: Dict[str, Any],
        model_dtype: str,
        seed: int,
    ) -> Dict[str, torch.Tensor]:
        """Activations at ``layer`` of every example of ``dataset``, computed once and then cached.

        Each item of ``dataset`` is a dict with the prompt (``text``), its counterfactual
        (``y_intervened_text``), and the indices of its label and environment (``y_categorical``,
        ``z_categorical``). The other arguments identify the cache entry.

        Returns ``activations`` and ``cf_activations`` [N, d_model], for the prompts and their
        counterfactuals, with ``y_labels`` and ``z_labels`` [N].
        """
        path = cache.cache_path(
            self.config.cache_dir,
            model_name=model_name,
            layer=layer,
            dataset_name=dataset_name,
            split=split,
            dataset_config=dataset_config,
            model_dtype=model_dtype,
            seed=seed,
        )
        keys = ("activations", "cf_activations", "y_labels", "z_labels")
        if path.exists():
            print(f"Loading cached activations from {path}")
            data = torch.load(path, map_location="cpu")
            return {key: data[key] for key in keys}

        columns = {key: [] for key in keys}
        loader = DataLoader(dataset, batch_size=self.config.batch_size, shuffle=False)
        for batch in tqdm(loader, desc=f"Extracting {dataset_name}/{split} activations at layer {layer}"):
            columns["activations"].append(self._last_token_activations(batch["text"], layer))
            columns["cf_activations"].append(self._last_token_activations(batch["y_intervened_text"], layer))
            columns["y_labels"].append(batch["y_categorical"])
            columns["z_labels"].append(batch["z_categorical"])
        data = {key: torch.cat(values) for key, values in columns.items()}
        cache.save(path, data)
        return data
