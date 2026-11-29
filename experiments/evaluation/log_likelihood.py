"""Log-likelihood ratio of the original over the counterfactual response under intervention (GMLR)."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Union

import torch
import torch.nn.functional as F

from experiments.evaluation.utils import prepare_intervention_kwargs


@dataclass
class TokenizedData:
    """Container for pre-tokenized evaluation data."""
    og_input_ids: torch.Tensor  # prompt + original response
    og_attention_mask: torch.Tensor
    cf_input_ids: torch.Tensor  # prompt + counterfactual response
    cf_attention_mask: torch.Tensor
    prompt_lengths: torch.Tensor  # number of prompt tokens
    y_labels: torch.Tensor
    z_labels: torch.Tensor


def compute_response_log_likelihood(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_lengths: torch.Tensor,
    max_response_tokens: int
) -> torch.Tensor:
    """Compute log likelihood of response tokens.

    Args:
        logits: Model output logits [batch_size, seq_len, vocab_size]
        input_ids: Token IDs [batch_size, seq_len]
        attention_mask: Attention mask [batch_size, seq_len]
        prompt_lengths: Number of prompt tokens per sample [batch_size]
        max_response_tokens: Maximum response tokens to evaluate

    Returns:
        Average log likelihood per response [batch_size]
    """
    batch_size = logits.shape[0]
    seq_len = logits.shape[1]

    # Position t of the shifted tensors holds the prediction of token t + 1.
    shifted_logits = logits[:, :-1, :]  # [B, L-1, V]
    shifted_labels = input_ids[:, 1:]    # [B, L-1]
    shifted_mask = attention_mask[:, 1:] # [B, L-1]

    log_probs = F.log_softmax(shifted_logits, dim=-1)

    token_log_probs = torch.gather(
        log_probs,
        dim=2,
        index=shifted_labels.unsqueeze(-1)
    ).squeeze(-1)  # [B, L-1]

    positions = torch.arange(seq_len - 1, device=logits.device).unsqueeze(0)  # [1, L-1]

    # After the shift, the first response token is at position prompt_length - 1.
    response_start = prompt_lengths - 1  # [B]
    response_end = torch.minimum(
        response_start + max_response_tokens,
        shifted_mask.sum(dim=1)  # end of the sequence
    )  # [B]

    response_mask = (
        (positions >= response_start.unsqueeze(1)) &
        (positions < response_end.unsqueeze(1)) &
        (shifted_mask.bool())
    )  # [B, L-1]

    masked_log_probs = token_log_probs * response_mask.float()
    sum_log_probs = masked_log_probs.sum(dim=1)
    num_tokens = response_mask.sum(dim=1).clamp(min=1)

    avg_log_likelihood = sum_log_probs / num_tokens

    return avg_log_likelihood


def evaluate_log_likelihood_ratio(
    llm_model,
    dataloader,
    directions: Union[torch.Tensor, List[torch.Tensor]],
    intervention_type: str,
    layers: List[int],
    max_response_tokens: int = 5,
    device: str = "cuda",
    **intervention_kwargs,
) -> Dict[str, float]:
    """Geometric mean likelihood ratio (GMLR) of the original over the counterfactual response.

    For every example the model is run under the intervention on the prompt followed by the original
    response and on the prompt followed by the counterfactual response. The log ratio of an example
    is the mean log-likelihood of the first ``max_response_tokens`` response tokens of the original
    minus that of the counterfactual. A ratio below 1 means the intervention made the counterfactual
    response the more likely one.

    Args:
        llm_model: wrapper with ``forward_with_intervention``.
        dataloader: the log-likelihood loader built in ``experiments/studies/context.py``.
        directions: the shared direction, optionally followed by one residual per environment.
        intervention_type: "patch" or "ablate_and_add".
        layers: layers whose output is edited.
        **intervention_kwargs: ``strength``.

    Returns:
        ``overall_ratio`` and one ``env_{z}_ratio`` per environment: the exponential of the mean
        log ratio over all examples and over the examples of environment ``z``.
    """
    if isinstance(directions, torch.Tensor):
        directions = [directions]

    all_log_ratios = []
    all_z_labels = []
    for batch in dataloader:
        (acts, cf_acts, og_ids, og_mask, cf_ids, cf_mask, prompt_lens, y_labels, z_labels) = batch

        og_ids = og_ids.to(device)
        og_mask = og_mask.to(device)
        cf_ids = cf_ids.to(device)
        cf_mask = cf_mask.to(device)
        prompt_lens = prompt_lens.to(device)
        z_labels = z_labels.to(device)

        prepared_kwargs = prepare_intervention_kwargs(
            intervention_type,
            y_labels=y_labels.to(device),
            z_labels=z_labels,
            cf_acts=cf_acts.to(device),
            **intervention_kwargs,
        )

        def response_log_likelihood(input_ids, attention_mask):
            logits = llm_model.forward_with_intervention(
                input_ids=input_ids,
                attention_mask=attention_mask,
                intervention_type=intervention_type,
                directions=directions,
                layers=layers,
                **prepared_kwargs,
            )
            return compute_response_log_likelihood(logits, input_ids, attention_mask, prompt_lens, max_response_tokens)

        log_ratio = response_log_likelihood(og_ids, og_mask) - response_log_likelihood(cf_ids, cf_mask)
        all_log_ratios.append(log_ratio.cpu())
        all_z_labels.append(z_labels.cpu())

    all_log_ratios = torch.cat(all_log_ratios)
    all_z_labels = torch.cat(all_z_labels)

    results = {"overall_ratio": torch.exp(torch.tensor(all_log_ratios.mean().item())).item()}
    for z in torch.unique(all_z_labels):
        env_log_ratio = all_log_ratios[all_z_labels == z].mean().item()
        results[f"env_{z.item()}_ratio"] = torch.exp(torch.tensor(env_log_ratio)).item()
    return results


def prepare_tokenized_data(
    dataset_items: List[Dict],
    tokenizer,
    is_instruction_tuned: bool = False,
    max_length: Optional[int] = None
) -> TokenizedData:
    """Prepare and tokenize data for log likelihood evaluation.

    Args:
        dataset_items: List of dataset items with required fields:
            - text: prompt text
            - response: original response
            - y_intervened_response: counterfactual response
            - y_categorical: y label
            - z_categorical: z label
        tokenizer: HuggingFace tokenizer
        is_instruction_tuned: Whether the model uses chat formatting
        max_length: Maximum sequence length (None for model's default)

    Returns:
        TokenizedData object with all sequences tokenized and padded to same length
    """
    def get_ll_prompt_text(item: Dict) -> str:
        """Use an LL-specific prompt when available, otherwise fall back to text."""
        return item.get("ll_prompt_text", item["text"]).strip()

    if is_instruction_tuned and hasattr(tokenizer, 'apply_chat_template'):
        og_texts = []
        cf_texts = []
        prompt_texts = []

        for item in dataset_items:
            prompt_text = get_ll_prompt_text(item)

            og_chat = [
                {"role": "user", "content": prompt_text},
                {"role": "assistant", "content": item['response'].strip()}
            ]
            cf_chat = [
                {"role": "user", "content": prompt_text},
                {"role": "assistant", "content": item['y_intervened_response'].strip()}
            ]

            og_texts.append(tokenizer.apply_chat_template(og_chat, tokenize=False))
            cf_texts.append(tokenizer.apply_chat_template(cf_chat, tokenize=False))

            # The prompt alone, up to where the response starts, to count its tokens.
            prompt_chat = [{"role": "user", "content": prompt_text}]
            prompt_texts.append(
                tokenizer.apply_chat_template(prompt_chat, tokenize=False, add_generation_prompt=True)
            )
    else:
        prompt_texts = [get_ll_prompt_text(item) for item in dataset_items]
        og_texts = [
            f"{prompt_text} {item['response'].strip()}"
            for prompt_text, item in zip(prompt_texts, dataset_items)
        ]
        cf_texts = [
            f"{prompt_text} {item['y_intervened_response'].strip()}"
            for prompt_text, item in zip(prompt_texts, dataset_items)
        ]

    # Tokenize the original and counterfactual sequences together so that they are padded to the same length.
    all_texts = og_texts + cf_texts
    all_tokens = tokenizer(
        all_texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt"
    )

    n_samples = len(dataset_items)
    og_tokens = {
        "input_ids": all_tokens["input_ids"][:n_samples],
        "attention_mask": all_tokens["attention_mask"][:n_samples]
    }
    cf_tokens = {
        "input_ids": all_tokens["input_ids"][n_samples:],
        "attention_mask": all_tokens["attention_mask"][n_samples:]
    }

    prompt_tokens = tokenizer(
        prompt_texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt"
    )

    prompt_lengths = prompt_tokens["attention_mask"].sum(dim=1)

    y_labels = torch.tensor([item["y_categorical"] for item in dataset_items])
    z_labels = torch.tensor([item["z_categorical"] for item in dataset_items])

    return TokenizedData(
        og_input_ids=og_tokens["input_ids"],
        og_attention_mask=og_tokens["attention_mask"],
        cf_input_ids=cf_tokens["input_ids"],
        cf_attention_mask=cf_tokens["attention_mask"],
        prompt_lengths=prompt_lengths,
        y_labels=y_labels,
        z_labels=z_labels
    )
