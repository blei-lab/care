# Hyperparameter tuning

Every trained method is tuned separately for each setting, on a validation split drawn from the
training distribution. The tuned configurations used in the paper are already in
`experiments/configs/<setting>/methods_tuned.yaml`; these scripts reproduce them.

Two kinds of files configure the tuning:

- `experiments/configs/<setting>/studies/tuning.yaml`: the tuning study of a setting (experiment,
  starting methods config, seeds, output folder);
- `experiments/configs/sweeps/<method>.yaml`: the W&B grid over the hyperparameters of a method
  (`care_invariance`, `care_irm`, `care_groupdro`, `simple_lr`, `posthoc_lr`, `irm`, `vrex`,
  `group_dro`). The grid is the same for every setting. Each parameter overrides the entry of the
  same name in the method's config in `methods_base.yaml`.

The three CARE methods are one sweep per regularizer (`care_invariance` is CARE with V-REx). Each
of them also covers regularizer weight 0, which is CARE without a regularizer (CARE-Base).

## 1. Run the sweeps

```bash
python experiments/scripts/tuning/create_sweep.py \
    experiments/configs/<setting>/studies/tuning.yaml <method> --project <project>   # prints the sweep id
wandb agent <entity>/<project>/<sweep_id>                                            # run several in parallel
```

Each trial (`sweep_agent.py`) trains the method with one grid point for every seed of the study,
with the data and the train/validation split fixed, and evaluates validation probe accuracy and
GMLR. It writes a folder under `experiment_outputs/<setting>/tuning_trials/<method>/`.

To run one trial without W&B:

```bash
python experiments/scripts/tuning/run_trial.py \
    --study-config experiments/configs/<setting>/studies/tuning.yaml --method <method> \
    --sweep-id <name> --run-id <unique id> --patch-json '{"lr": 0.0005}'
```

## 2. Select the best configuration of each sweep

```bash
python experiments/scripts/tuning/finalize.py \
    experiments/configs/<setting>/studies/tuning.yaml <method> --sweep-id <sweep_id>
```

This applies the Pareto-rank rule (`experiments/studies/tuning_selection.py`) to the trials of the
sweep and writes `best_method_spec.yaml`, with the trial table and the Pareto front, to
`experiment_outputs/<setting>/tuning_finalized/<method>/`. Single-direction methods are selected
on validation probe accuracy and GMLR; CARE and post-hoc LR on both metrics for both the shared
and the combined inference mode. The metric W&B shows for a sweep is the first of these
objectives and plays no role in the selection.

## 3. Write the tuned methods config

```bash
python experiments/scripts/tuning/merge_tuned_methods.py \
    experiments/configs/<setting>/methods_base.yaml \
    experiments/configs/<setting>/methods_tuned.yaml \
    experiment_outputs/<setting>/tuning_finalized
```

The distribution-shift studies read `methods_tuned.yaml` and train all three CARE methods.

## 4. Select the CARE variant

```bash
python experiments/scripts/tuning/select_best_care_variant.py experiment_outputs/<setting>
```

This applies the same rule to the three finalized CARE winners of the setting. The paper reports
the winner; `experiments/scripts/analysis/make_main_table.py` lists the choice for each setting.
