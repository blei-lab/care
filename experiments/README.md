# Experiments

This folder holds the data handling, the
language-model wrappers, the comparison methods, the evaluation metrics, the study runner, configurations and scripts. The method itself
lives in [`care/`](../care).

Run every command from the repository root.

## Layout

```
configs/<setting>/     experiment, method, and study configurations of one setting (YAML)
data/                  dataset adapters, and sampling to a target label-environment distribution
extraction/            activation extraction and its on-disk cache
models/                language-model wrappers with the interventions along concept directions
baselines/             DIM, logistic regression, post-hoc LR, IRM, V-REx, GroupDRO, Arditi et al.
evaluation/            probe accuracy, log-likelihood ratio (GMLR), generation, LLM judge
studies/               the study runner and the studies built on it
schema/                the configuration dataclasses and their YAML loaders
scripts/               entry points
```

## Setup

```bash
pip install -e ".[experiments]"
```

`uv.lock` records the package versions used for the paper (`uv sync --extra experiments`).

- **Data.** The datasets are not in this repository. [`data/README.md`](data/README.md) lists the
  sources and the scripts that prepare them.
- **Models.** The experiments use `openai-community/gpt2`, `google/gemma-2b-it`,
  `Qwen/Qwen2.5-7B-Instruct`, and `mistralai/Ministral-3-3B-Base-2512` from the Hugging Face Hub.
  Gated models need a Hugging Face token with access. Models run on `cuda` by default; set
  `model.device: cpu` in a setting's `experiment.yaml` to run on CPU (practical for GPT-2 only).
- **Arditi et al. baseline.** The refusal setting on Gemma compares against the refusal direction
  published by Arditi et al. (2024). Download `pipeline/runs/gemma-2b-it/direction.pt` from
  <https://github.com/andyrdt/refusal_direction> and save it as
  `arditi_baseline_directions/gemma-2b-it/direction.pt`.
- **LLM judge.** The generation metrics call an OpenAI model and need `OPENAI_API_KEY`.

## Settings

A setting is a task, a model, and the layer where activations are read.

| Task (environments) | Model | Layer | `configs/` folder |
| --- | --- | --- | --- |
| Subject-verb agreement (simple vs. relative-clause prefix) | GPT-2 | 10 | `subject_verb_prompt_type_unbalanced_gpt2_l10` |
| | GPT-2 | 11 | `subject_verb_prompt_type_unbalanced_gpt2_l11` |
| | Gemma-2B | 10 | `subject_verb_prompt_type_unbalanced_gemma2bit_l10` |
| | Ministral-3B | 10 | `subject_verb_prompt_type_unbalanced_ministral_l10` |
| Refusal of harmful prompts (vanilla vs. adversarial prompt) | Gemma-2B | 10 | `refusal_prompt_type_gemma2bit_l10` |
| | Qwen2.5-7B | 10 | `refusal_prompt_type_qwen7b_l10` |
| | Qwen2.5-7B | 15 | `refusal_prompt_type_qwen7b_l15` |
| Toxicity (target group of the statement) | GPT-2 | 9 | `toxigen_target_group_lgbtq_gpt2_l9` |
| | GPT-2 | 11 | `toxigen_target_group_lgbtq_gpt2_l11` |
| | Ministral-3B | 10 | `toxigen_target_group_lgbtq_ministral_l10` |

Each folder contains:

- `experiment.yaml`: the dataset with its train and test distributions, the model, the extraction
  layer, and the evaluation settings (intervention type and strength).
- `methods_tuned.yaml`: every method with the hyperparameters selected on the validation split.
  These are the configurations behind the reported results.
- `methods_base.yaml`: every method with its starting hyperparameters, before tuning.
- `studies/`: the studies of this setting, including `tuning.yaml` for hyperparameter tuning.

The hyperparameter grids are the same for every setting and are in `configs/sweeps/`, one file for
each method (see [`scripts/tuning/README.md`](scripts/tuning/README.md)).

Method ids in the configs and result files:

| Id | Method |
| --- | --- |
| `care_invariance`, `care_irm`, `care_groupdro` | CARE with the V-REx, IRM, or GroupDRO regularizer. With `regularizer_weight: 0` the method is CARE-Base. |
| `dim` | Difference in means |
| `simple_lr` | Logistic regression |
| `posthoc_lr` | Post-hoc LR: a shared direction and per-environment corrections fit afterwards |
| `irm`, `vrex`, `group_dro` | IRM, V-REx, GroupDRO on a single direction |
| `external` | A precomputed direction (Arditi et al.) |

Each setting tunes the three CARE variants and reports the one that validation selects
(`scripts/tuning/select_best_care_variant.py`).

## Reproducing the results

### Main results under distribution shift

Every method is fit on the training environments for 20 initialization seeds and evaluated on test
sets with shifted label-environment correlation (subject-verb, refusal) or a shifted mix of
environments (ToxiGen).

```bash
python experiments/scripts/run_study.py experiments/configs/<setting>/studies/correlation_sweep.yaml         # subject-verb, refusal
python experiments/scripts/run_study.py experiments/configs/<setting>/studies/multi_environment_sweep.yaml   # ToxiGen
python experiments/scripts/analysis/make_main_table.py --root experiment_outputs
```

A study writes a run directory under `experiment_outputs/<setting>/distribution_shift/`:

- `raw_results.csv`: one row per method, seed, and test condition. `probe_acc_shared` and
  `probe_acc_combined` are the probe accuracies of the shared direction alone (CARE(S)) and of the
  shared direction plus the residual of each example's environment (CARE(C)).
  `llr_strength_<s>_shared_overall_ratio` and `llr_strength_<s>_combined_overall_ratio` are the
  GMLR of the two modes at intervention strength `s`.
- `aggregated_results.csv`: mean and 95% confidence interval over seeds.
- `artifacts/<method_id>/replicate_<seed>/directions.pt`: the learned directions, a dict with
  `shared`, `shared_bias`, `combined_bias`, and for methods with residuals one direction per
  environment. The scripts below start from these.

`make_main_table.py` prints the rows of the main results table, with the best mean per row and the
Holm-corrected paired t-tests that mark it as significant.

### Held-out environments and datasets

```bash
# ToxiGen target groups never seen in training (probe accuracy of the shared direction)
python experiments/scripts/evaluate_unseen_environments.py <toxigen run directory>
python experiments/scripts/analysis/plot_toxigen_unseen_probe_accuracy.py

# Refusal directions on WildGuard, a dataset never used for training
python experiments/scripts/data/prepare_wildguard_sample.py
python experiments/scripts/evaluate_wildguard_transfer.py <refusal run directory>
```

### Generation under intervention

```bash
python experiments/scripts/calculate_generation_metrics.py <refusal or ToxiGen run directory>
python experiments/scripts/analysis/refusal_answer_rates.py <refusal run directory>
```

The first script generates with and without intervention and has an LLM judge label every
generation. For ToxiGen it also writes the toxicity rates of the generation table. The second
script turns the refusal labels into the answer and refusal rates of the refusal generation table.

### Semi-synthetic study

Known concept directions are planted on real GPT-2 activations, so the recovered decomposition can
be compared with the truth.

```bash
python experiments/scripts/semisynthetic/build_noise_bank.py
python experiments/scripts/semisynthetic/study.py
python experiments/scripts/semisynthetic/make_paper_assets.py
```

### Sensitivity to environment-label noise

```bash
python experiments/scripts/run_study.py experiments/configs/subject_verb_prompt_type_unbalanced_ministral_l10/studies/label_noise.yaml
python experiments/scripts/run_study.py experiments/configs/subject_verb_prompt_type_unbalanced_gpt2_l10/studies/label_noise.yaml
python experiments/scripts/analysis/make_label_noise_table.py <ministral run directory> <gpt2 run directory>
```

### Hyperparameter tuning and ablations

[`scripts/tuning/README.md`](scripts/tuning/README.md) describes the sweeps and the selection
rule. `scripts/analysis/analyze_care_ablation_sweeps.py` computes the ablations of the CARE loss
terms and regularizers from the exported sweep tables.
