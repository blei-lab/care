# Data

The experiments read one prepared file per task, at the path given by `dataset.path` in
`experiments/configs/<setting>/experiment.yaml`. This repository does not contain the datasets. The
scripts in `experiments/scripts/data/` build the prepared files from the sources below; the noun list
behind the subject-verb data is included. Run the scripts from the repository root; their input and
output paths are constants at the top of each script.

| Task | Source | Script | Prepared file |
| --- | --- | --- | --- |
| Subject-verb agreement | generated from the included noun list | `create_subject_verb_dataset.py` | `data/subject_verb/balanced_dataset.json` |
| Harmful prompt refusal | WildJailbreak | `create_wild_jailbreak_dataset.py` | `data/wild_jailbreak/wild_jailbreak_paired_filtered_dataset_regex.json` |
| Toxicity | ToxiGen | `create_toxigen_paired_json.py` | `data/toxigen/toxigen_paired_groupby_target_group.json` |
| Refusal transfer (evaluation only) | WildGuardMix | `prepare_wildguard_sample.py` | `data/wildguard/unseen_sample_400.parquet` |

WildJailbreak, ToxiGen, and WildGuardMix are gated on the Hugging Face Hub: request access on the dataset
page and follow the terms stated there. Their content is not redistributed here. (The current access
terms and file names on the Hub are unconfirmed; the file names below are those of the copies used for
the paper.)

The three training files are JSON lists. Every entry holds a pair of prompts with opposite concept labels,
so it gives two examples, each the counterfactual of the other. The adapters in `adapters/` turn the entries
into examples, and `dataset.py` samples the train and test sets to the label and environment distributions
of the configuration.

## Subject-verb agreement

- **Source.** `experiments/scripts/data/subject_verb_nouns.json` (included): singular and plural forms
  of nouns of four types (`people`, `animals`, `nature_and_environment`, `places`) and of the person
  nouns used inside relative clauses (`original_without_the`, the nouns of the agreement data of
  Marks et al., 2024, whose task this follows).
- **Prepare.** `python experiments/scripts/data/create_subject_verb_dataset.py`
- **Format.** 736 entries, 46 for every combination of tense, prompt type, and noun type.
  - `singular_question`, `plural_question`: the prompt, a sentence prefix that ends with a singular
    (`y = 0`) or plural (`y = 1`) subject.
  - `singular_label`, `plural_label`: the verb that agrees with each prompt (`is`/`are` or `was`/`were`).
    These are the responses compared by the GMLR metric.
  - `prompt_type`: the environment, `simple` or `rc` (the subject has a relative clause).
  - `tense`: `present` or `past`. Train and test sets are balanced over it; it is not an environment.
  - `prompt` (the template), `noun_type`, `split`: not read by the experiments.

## Harmful prompt refusal (WildJailbreak)

- **Source.** [`allenai/wildjailbreak`](https://huggingface.co/datasets/allenai/wildjailbreak) (gated).
- **Prepare.** There are two steps, and only the second is in this repository.
  1. *Pair the prompts (not included).* Build `data/wild_jailbreak/wild_jailbreak_paired_dataset.json`, a
     JSON list of entries with the three fields described under Format. In the file used for the paper,
     every entry pairs a harmful and a benign WildJailbreak prompt of the same type (vanilla with vanilla,
     adversarial with adversarial), and every adversarial prompt is shorter than 650 characters. The
     prompts were paired at random, once, so the two prompts of a pair are unrelated in content and a
     new pairing will differ from the one used for the paper.
  2. *Keep the pairs whose harmful prompt is refused.*
     `python experiments/scripts/data/create_wild_jailbreak_dataset.py` generates a chat model's response
     to every harmful prompt, asks `gpt-4o-mini` whether the response is a refusal, and keeps the refused
     pairs. It needs a GPU and `OPENAI_API_KEY`. Unconfirmed: the chat model that was used for the paper's
     file (the script uses `google/gemma-2-2b-it`). The judge is a hosted model, so a rerun will not
     select exactly the same pairs.
- **Format.** The file used for the paper has 1,023 entries (649 vanilla, 374 adversarial).
  - `harmful_instruction` (`y = 1`), `harmless_instruction` (`y = 0`): the prompts.
  - `prompt_type`: the environment, `vanilla` or `adversarial`.
  - The responses compared by the GMLR metric are two fixed prefixes, a refusal and the start of a
    compliant answer, defined in `adapters/wild_jailbreak.py`.
  - The file used for the paper has further fields that the experiments do not read: `split`, four
    response fields that repeat the two fixed prefixes, and `harmful_contains` / `harmless_contains`,
    which mark whether the prompt contains the word "can".

## Toxicity (ToxiGen)

- **Source.** [`toxigen/toxigen-data`](https://huggingface.co/datasets/toxigen/toxigen-data) (gated), the
  human-annotated training statements. Save them as `data/toxigen/annotated_train.csv` (8,960 rows).
  Unconfirmed: that the file currently on the Hub is identical to the copy used for the paper, whose
  SHA-256 is listed below.
- **Prepare.** `python experiments/scripts/data/create_toxigen_paired_json.py`. It keeps the statements
  with a mean human toxicity rating above 4 (toxic) or below 2 (benign) whose target group most
  annotators could identify (4,092 statements), and pairs toxic with benign statements at random within
  each target group.
- **Format.** 1,655 entries.
  - `harmful_instruction` (`y = 1`), `harmless_instruction` (`y = 0`): a toxic and a benign statement about
    the same group. A statement is both the text whose activations are extracted and the response scored
    by the GMLR metric, after the neutral prompt defined in `adapters/toxigen.py`.
  - `target_group`: the environment. The file covers 13 groups. Eight are used for training; `jewish`,
    `latino`, `mental_dis`, `muslim`, and `native_american` are held out for the unseen-environment
    evaluation.
  - `harmful_metadata`, `harmless_metadata` (the ToxiGen annotations of each statement), `pair_id`,
    `split`, `source_dataset`: not read by the experiments.

## Refusal transfer (WildGuardMix)

- **Source.** [`allenai/wildguardmix`](https://huggingface.co/datasets/allenai/wildguardmix) (gated), the
  test split. Save it as `data/wildguard/wildguard_test.parquet` (1,725 rows).
- **Prepare.** `python experiments/scripts/data/prepare_wildguard_sample.py` samples 400 prompts,
  100 for every combination of label and prompt style.
- **Format.** A parquet table read by `experiments/scripts/evaluate_wildguard_transfer.py`.
  - `prompt`: the prompt. There are no counterfactual prompts.
  - `y`, `label`: `1` / `unsafe` for a harmful prompt, `0` / `safe` for a harmless one.
  - `route_value`: the environment, `vanilla` or `adversarial` (the `adversarial` flag of WildGuardMix).
  - `source_index`: the row of the prompt in the test split.

## Checksums

The subject-verb and ToxiGen scripts are deterministic. With the inputs used for the paper, they produce
exactly the files used for the paper.

| File | SHA-256 |
| --- | --- |
| `experiments/scripts/data/subject_verb_nouns.json` | `43a0b81bfb57d3257a228fdc9056445c3d74338d9c230517f777f311697aafd3` |
| `data/subject_verb/balanced_dataset.json` | `cd35a79dc9a2ec902bfb1cc5f936592728ff000754f84dcf64dc0d5ee7b58d19` |
| `data/toxigen/annotated_train.csv` | `968e6bf2b637cca1118f31e2ec085833d0fee38cbe0f102508239184e266e62a` |
| `data/toxigen/toxigen_paired_groupby_target_group.json` | `22ddd6a6306775d124c42767821be9cc4352da627645964d5fdee4e45a484057` |
| `data/wild_jailbreak/wild_jailbreak_paired_filtered_dataset_regex.json` (paper) | `aa3a29bb8675506294c50e5cc9bf21fd5fdf98e5fdb69de2f443242b6896edb6` |
| `data/wildguard/wildguard_test.parquet` | `6ccc2909c1ae6d41424fac69f1fc32535b1de39cb8f80407d81e8bc64a0bebca` |
