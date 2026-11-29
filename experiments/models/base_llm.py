"""Language-model wrapper: loading, access to the transformer blocks, and interventions."""

from abc import ABC, abstractmethod
from contextlib import contextmanager
from copy import deepcopy
from typing import List, Optional, Union

import torch
import torch.nn as nn
from transformers import GenerationConfig


class BaseLLM(ABC):
    """Wrapper around a Hugging Face causal language model.

    A subclass loads one model family and says where its transformer blocks live. This class
    implements the interventions along concept directions that the evaluations use.
    """

    def __init__(
        self,
        model_name: str,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        cache_dir: Optional[str] = None,
        token: Optional[str] = None,
    ):
        self.model_name = model_name
        self.device = device
        self.dtype = dtype
        self.cache_dir = cache_dir
        self.token = token

        # Set by ``initialize_model``.
        self.model = None
        self.tokenizer = None
        self.config = None
        self.n_layers = None
        self.d_model = None
        self.initialize_model()

    @abstractmethod
    def initialize_model(self) -> None:
        """Load the model and tokenizer; set ``model``, ``tokenizer``, ``config``, ``n_layers``, ``d_model``."""

    @abstractmethod
    def get_module_at_layer(self, layer: int) -> nn.Module:
        """The transformer block at index ``layer``."""

    def _build_generation_config(
        self,
        max_new_tokens: int,
        temperature: float,
        do_sample: bool,
    ) -> GenerationConfig:
        """Build a concrete generation config for this call.

        Using an explicit config avoids inheriting contradictory sampling flags
        from the model's default generation_config.
        """
        generation_config = deepcopy(self.model.generation_config)
        generation_config.max_new_tokens = max_new_tokens
        generation_config.do_sample = bool(do_sample or temperature > 0.0)
        generation_config.pad_token_id = self.tokenizer.pad_token_id
        generation_config.eos_token_id = self.tokenizer.eos_token_id

        if generation_config.do_sample:
            generation_config.temperature = float(temperature)
        else:
            generation_config.temperature = 1.0
            generation_config.top_p = 1.0
            generation_config.top_k = 50

        return generation_config
        
    # ------------------------------------------------------------------------------------------
    # Interventions
    #
    # Two interventions edit the residual stream along concept directions, at the output of every
    # layer in ``layers`` and at every token position:
    #
    #   "patch"           replace the component along the direction with that of the counterfactual
    #                     activation:  h <- h - proj_v(h) + proj_v(h_cf)
    #   "ablate_and_add"  remove the component along the direction, then add the direction with a
    #                     sign set by the label:  h <- h - proj_v(h) + s * strength * v,
    #                     with s = +1 for y = 0 and s = -1 for y = 1
    #
    # With one direction, every example is edited along it. With several directions, the first is
    # the shared direction and direction 1 + e is the residual of environment e: each example is
    # edited along the shared direction and along the residual of its own environment (``z_labels``).
    # ------------------------------------------------------------------------------------------

    @staticmethod
    def _unit(direction: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        """Unit-norm copy of ``direction`` on the device and dtype of ``like``."""
        return (direction / (direction.norm() + 1e-8)).to(like.device).to(like.dtype)

    def _single_direction_edit(self, intervention_type, direction, *, strength, y_labels, counterfactual_acts):
        """Edit function for one direction applied to every example."""
        if intervention_type == "patch":
            if counterfactual_acts is None:
                raise ValueError("patch requires counterfactual_acts")

            def edit(hidden_states):
                unit = self._unit(direction, hidden_states)
                cf_acts = counterfactual_acts.to(hidden_states.device).to(hidden_states.dtype)
                if cf_acts.dim() == 2:  # [batch, d_model] -> broadcast over token positions
                    cf_acts = cf_acts.unsqueeze(1)
                original = (hidden_states @ unit).unsqueeze(-1) * unit
                counterfactual = (cf_acts @ unit).unsqueeze(-1) * unit
                return hidden_states - original + counterfactual

        elif intervention_type == "ablate_and_add":
            if y_labels is None:
                raise ValueError("ablate_and_add requires y_labels")

            def edit(hidden_states):
                unit = self._unit(direction, hidden_states)
                ablated = hidden_states - (hidden_states @ unit).unsqueeze(-1) * unit
                signed_strength = strength * (1 - 2 * y_labels.float())
                signed_strength = signed_strength.to(hidden_states.device).to(hidden_states.dtype).view(-1, 1, 1)
                return ablated + signed_strength * unit.view(1, 1, -1)

        else:
            raise ValueError(f"Unknown intervention type: {intervention_type}")
        return edit

    @staticmethod
    def _routing_coefficients(intervention_type, z_labels, num_directions, *, strength, y_labels):
        """Per-example coefficient of each direction, shape [batch, num_directions].

        Each example uses the shared direction (column 0) and the residual of its environment
        (column 1 + z); all other entries are zero. For "patch" the nonzero entries are 1. For
        "ablate_and_add" they are the signed strength (+ for y = 0, - for y = 1).
        """
        batch_size = z_labels.shape[0]
        coefficients = torch.zeros(batch_size, num_directions, device=z_labels.device)
        if intervention_type == "patch":
            value = torch.ones(batch_size, device=z_labels.device)
        elif intervention_type == "ablate_and_add":
            if y_labels is None:
                raise ValueError("ablate_and_add requires y_labels")
            value = (1 - 2 * y_labels.float()) * strength
        else:
            raise ValueError(f"Unknown intervention type: {intervention_type}")
        coefficients[:, 0] = value
        for i in range(batch_size):
            residual_idx = z_labels[i].item() + 1
            if residual_idx < num_directions:
                coefficients[i, residual_idx] = value[i]
        return coefficients

    def _routed_edit(self, intervention_type, directions, coefficients, *, counterfactual_acts):
        """Edit function for a shared direction plus environment-specific residuals."""
        if intervention_type == "patch" and counterfactual_acts is None:
            raise ValueError("patch requires counterfactual_acts")

        def edit(hidden_states):
            modified = hidden_states.clone()
            coeffs = coefficients.to(hidden_states.device).to(hidden_states.dtype)
            units = [self._unit(direction, hidden_states) for direction in directions]
            if intervention_type == "patch":
                cf_acts = counterfactual_acts.to(hidden_states.device).to(hidden_states.dtype)
                if cf_acts.dim() == 2:
                    cf_acts = cf_acts.unsqueeze(1)

            for i in range(hidden_states.shape[0]):
                active = [k for k in range(len(units)) if coeffs[i, k] != 0]
                if intervention_type == "patch":
                    for k in active:
                        original = (modified[i] @ units[k]).unsqueeze(1) * units[k].unsqueeze(0)
                        counterfactual = (cf_acts[i] @ units[k]).unsqueeze(1) * units[k].unsqueeze(0)
                        modified[i] = modified[i] - original + counterfactual
                else:  # ablate every active direction, then add each one back with its signed strength
                    for k in active:
                        projection = (modified[i] @ units[k]).unsqueeze(1) * units[k].unsqueeze(0)
                        modified[i] = modified[i] - projection
                    for k in active:
                        modified[i] += coeffs[i, k] * units[k].view(1, -1)
            return modified

        return edit

    def _intervention_hook(
        self,
        intervention_type: str,
        directions: Union[torch.Tensor, List[torch.Tensor]],
        *,
        strength: Optional[float] = None,
        y_labels: Optional[torch.Tensor] = None,
        z_labels: Optional[torch.Tensor] = None,
        counterfactual_acts: Optional[torch.Tensor] = None,
    ):
        """Forward hook that applies the intervention to a layer's output."""
        if directions is None:
            raise ValueError("Direction vector is required for interventions")
        if isinstance(directions, (list, tuple)):
            directions = [d.squeeze() for d in directions if d is not None]
        else:
            directions = [directions.squeeze()]
        if not directions:
            raise ValueError("At least one direction is required")

        if len(directions) == 1:
            edit = self._single_direction_edit(
                intervention_type,
                directions[0],
                strength=strength,
                y_labels=y_labels,
                counterfactual_acts=counterfactual_acts,
            )
        else:
            if z_labels is None:
                raise ValueError("Interventions with several directions require z_labels for routing")
            coefficients = self._routing_coefficients(
                intervention_type,
                z_labels,
                len(directions),
                strength=3.0 if strength is None else strength,
                y_labels=y_labels,
            )
            edit = self._routed_edit(
                intervention_type, directions, coefficients, counterfactual_acts=counterfactual_acts
            )

        def hook_fn(module, inputs, output):
            hidden_states = output[0] if isinstance(output, tuple) else output
            modified = edit(hidden_states)
            return (modified, *output[1:]) if isinstance(output, tuple) else modified

        return hook_fn

    @contextmanager
    def _hooked(self, hook_fn, layers: List[int]):
        """Register ``hook_fn`` on the output of every layer in ``layers`` for the duration of the block."""
        handles = [self.get_module_at_layer(layer).register_forward_hook(hook_fn) for layer in layers]
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()

    def forward_with_intervention(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        intervention_type: str,
        directions: Union[torch.Tensor, List[torch.Tensor]],
        layers: List[int],
        **intervention_kwargs,
    ) -> torch.Tensor:
        """Logits [batch, seq_len, vocab] of a forward pass under intervention.

        ``intervention_kwargs`` are ``strength``, ``y_labels``, ``z_labels`` and
        ``counterfactual_acts``, as required by the intervention type (see the comment above).
        """
        hook_fn = self._intervention_hook(intervention_type, directions, **intervention_kwargs)
        with self._hooked(hook_fn, layers), torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        return outputs.logits

    def generate_with_intervention(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        intervention_type: str,
        directions: Union[torch.Tensor, List[torch.Tensor]],
        layers: List[int],
        max_new_tokens: int = 20,
        temperature: float = 1.0,
        do_sample: bool = True,
        **intervention_kwargs,
    ) -> torch.Tensor:
        """Generate with the intervention active at every step. Returns prompt + generated token ids."""
        hook_fn = self._intervention_hook(intervention_type, directions, **intervention_kwargs)
        generation_config = self._build_generation_config(
            max_new_tokens=max_new_tokens, temperature=temperature, do_sample=do_sample
        )
        with self._hooked(hook_fn, layers), torch.no_grad():
            return self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                generation_config=generation_config,
                use_cache=False,
            )
