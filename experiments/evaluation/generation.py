"""Text generation with and without intervention."""

from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
from torch.utils.data import DataLoader

from .utils import prepare_intervention_kwargs


@dataclass
class TokenizedGenerationPrompts:
    """Tokenized generation prompts, padded on the right."""

    input_ids: torch.Tensor
    attention_mask: torch.Tensor


def prepare_generation_prompts(
    dataset_items: List[Dict],
    tokenizer,
    is_instruction_tuned: bool = False,
    max_length: Optional[int] = None,
) -> TokenizedGenerationPrompts:
    """Tokenize the generation prompt of every example.

    The prompt is the example's ``generation_prompt_text`` if it has one and its ``text`` otherwise.
    For an instruction-tuned model it is wrapped as a user turn of the chat template.
    """
    prompts = [item.get("generation_prompt_text", item["text"]).strip() for item in dataset_items]
    if is_instruction_tuned:
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
            for prompt in prompts
        ]
    tokens = tokenizer(prompts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    return TokenizedGenerationPrompts(input_ids=tokens["input_ids"], attention_mask=tokens["attention_mask"])


def generate(
    llm_model,
    dataloader: DataLoader,
    *,
    max_new_tokens: int,
    temperature: float,
    seed: int,
    num_samples: int = 1,
    directions: Optional[List[torch.Tensor]] = None,
    intervention_type: Optional[str] = None,
    layers: Optional[List[int]] = None,
    strength: Optional[float] = None,
) -> Dict[str, List]:
    """Generate a continuation of every prompt in ``dataloader`` (the generation loader of a study).

    Without ``directions`` the model generates as is: greedily for ``temperature=0`` and by sampling
    otherwise. With ``directions`` it generates under the intervention ``intervention_type`` of the
    given ``strength`` at ``layers`` (see ``BaseLLM``), always by sampling: at ``temperature``, or at
    temperature 1 for ``temperature=0``.

    The loader is passed over ``num_samples`` times; pass ``i`` is seeded with ``seed + i``.

    Returns one entry per prompt and pass, in loader order within a pass: ``prompts``, ``texts``
    (prompt and continuation), ``responses`` (continuation only), ``y_labels``, ``z_labels`` and
    ``sample_ids`` (index of the pass).
    """
    tokenizer = llm_model.tokenizer
    device = llm_model.device
    config = llm_model._build_generation_config(
        max_new_tokens=max_new_tokens, temperature=temperature, do_sample=temperature > 0
    )
    outputs: Dict[str, List] = {
        "prompts": [], "texts": [], "responses": [], "y_labels": [], "z_labels": [], "sample_ids": []
    }

    for sample_id in range(num_samples):
        torch.manual_seed(seed + sample_id)
        for _, cf_acts, input_ids, attention_mask, y_labels, z_labels in dataloader:
            # The loader pads prompts on the right; generation needs them padded on the left.
            lengths = attention_mask.sum(dim=1).tolist()
            width = max(lengths)
            left_ids = input_ids.new_full((len(lengths), width), tokenizer.pad_token_id)
            left_mask = attention_mask.new_zeros((len(lengths), width))
            for row, length in enumerate(lengths):
                left_ids[row, width - length:] = input_ids[row, :length]
                left_mask[row, width - length:] = 1
            left_ids, left_mask = left_ids.to(device), left_mask.to(device)

            with torch.no_grad():
                if directions is None:
                    token_ids = llm_model.model.generate(
                        input_ids=left_ids, attention_mask=left_mask, generation_config=config
                    )
                else:
                    # ``generate_with_intervention`` resolves the decoding settings a second time,
                    # from the ones in ``config``. For temperature 0 these are (temperature=1,
                    # do_sample=False), which it resolves to sampling at temperature 1. The refusal
                    # generations of the paper (configured with temperature 0) were produced this way.
                    token_ids = llm_model.generate_with_intervention(
                        input_ids=left_ids,
                        attention_mask=left_mask,
                        intervention_type=intervention_type,
                        directions=directions,
                        layers=layers,
                        max_new_tokens=config.max_new_tokens,
                        temperature=config.temperature,
                        do_sample=config.do_sample,
                        **prepare_intervention_kwargs(
                            intervention_type,
                            strength=strength,
                            y_labels=y_labels.to(device),
                            z_labels=z_labels,
                            cf_acts=cf_acts.to(device),
                        ),
                    )

            outputs["texts"].extend(tokenizer.batch_decode(token_ids, skip_special_tokens=True))
            outputs["responses"].extend(
                tokenizer.decode(row[width:], skip_special_tokens=True).strip() for row in token_ids
            )
            outputs["prompts"].extend(
                tokenizer.decode(input_ids[row, :length], skip_special_tokens=True)
                for row, length in enumerate(lengths)
            )
            outputs["y_labels"].extend(y_labels.tolist())
            outputs["z_labels"].extend(z_labels.tolist())
            outputs["sample_ids"].extend([sample_id] * len(lengths))
    return outputs
