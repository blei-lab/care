"""Loading of models and tokenizers from Hugging Face."""

import os
from typing import Any, Optional, Tuple

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Mistral3ForConditionalGeneration,
    MistralCommonBackend,
)


def _resolve_hf_token(token: Optional[str]) -> Optional[str]:
    """The Hugging Face token given as argument, or else the one in the environment."""
    if token is not None:
        return token
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def _get_device_map(device: str) -> Optional[dict[str, str]]:
    """Device map that keeps the whole model on one CUDA device (``None`` for other devices)."""
    if device.startswith("cuda"):
        return {"": "cuda:0" if device == "cuda" else device}
    return None


def _configure_tokenizer_padding(tokenizer: Any) -> None:
    """Pad with the end-of-sequence token if there is no padding token; pad and truncate on the right."""
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token_id", None) is not None:
        try:
            tokenizer.pad_token = tokenizer.eos_token
        except (AttributeError, TypeError):
            pass

        try:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        except (AttributeError, TypeError):
            pass

    if hasattr(tokenizer, "padding_side"):
        tokenizer.padding_side = "right"

    if hasattr(tokenizer, "truncation_side"):
        tokenizer.truncation_side = "right"


def load_model_and_tokenizer(
    model_name: str,
    device: str,
    dtype: torch.dtype,
    cache_dir: Optional[str] = None,
    token: Optional[str] = None,
) -> Tuple[Any, Any]:
    """Load a model in evaluation mode on ``device``, and its tokenizer.

    Ministral 3 is loaded with its own model class and the Mistral tokenizer backend; the other
    models go through the ``Auto`` classes.
    """
    token = _resolve_hf_token(token)
    print(f"Loading model: {model_name}")

    if "ministral" in model_name.lower():
        tokenizer_class, model_class, model_kwargs = MistralCommonBackend, Mistral3ForConditionalGeneration, {}
    else:
        tokenizer_class, model_class, model_kwargs = AutoTokenizer, AutoModelForCausalLM, {"trust_remote_code": True}

    tokenizer = tokenizer_class.from_pretrained(model_name, cache_dir=cache_dir, trust_remote_code=True, token=token)
    _configure_tokenizer_padding(tokenizer)

    model = model_class.from_pretrained(
        model_name,
        cache_dir=cache_dir,
        dtype=dtype,
        device_map=_get_device_map(device),
        low_cpu_mem_usage=True,
        token=token,
        **model_kwargs,
    )
    if not device.startswith("cuda"):
        model = model.to(device)
    model.eval()
    return model, tokenizer


def get_model_class(model_name: str) -> type:
    """The wrapper class for a Hugging Face model name."""
    # Imported here because the wrappers import this module.
    from experiments.models.gemma import GemmaModel
    from experiments.models.gpt2 import GPT2Model
    from experiments.models.ministral import MinistralModel
    from experiments.models.qwen import QwenModel

    wrappers = {"gemma": GemmaModel, "gpt2": GPT2Model, "ministral": MinistralModel, "qwen": QwenModel}
    for family, wrapper in wrappers.items():
        if family in model_name.lower():
            return wrapper
    raise ValueError(f"Unknown model type for: {model_name}. Supported models: {', '.join(wrappers)}")
