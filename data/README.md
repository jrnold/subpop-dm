# Data

Everything here except this file is tracked by DVC. Point DVC at your own storage first (see the README), then run `dvc pull` if you have a copy, or rebuild from the raw downloads.

The Pew microdata and anything holding cell shares never go anywhere public: not git, a public repo, a published artifact or a public Kaggle dataset. Private third-party storage (the GCS bucket, a private Kaggle dataset, a private W&B project) is fine. See `docs/notes/pew-license.md` for the rule and what Pew's terms say.

## Raw sources (`dvc add`)

| Path | Source | Retrieved | Notes |
|---|---|---|---|
| `raw/pew/W{n}_*.zip` | Pew Research Center American Trends Panel, one zip per wave from `https://www.pewresearch.org/dataset/american-trends-panel-wave-{n}/` (requires a Pew account and accepting the ATP data license) | 2026-11-24 | The 53 waves SubPOP-Train uses: W68–81, 83–85, 87, 88, 90, 91, 93, 95, 96, 98, 99, 103–121, 124–131 (the keys of `subpop-train_parsed-qkeys.json`). The README's "waves 61–132" includes OpinionQA waves and waves SubPOP dropped. Also the 36 public waves after SubPOP's cutoff, W132–135, 137–159 and 161–169 (Aug 2023 – May 2025), which have no refined question text or parsed qkeys yet. W136 was cancelled and W160 isn't public. 280 MB in all. |
| `raw/gss/2022_stata.zip` | NORC General Social Survey 2022, Stata release, `https://gss.norc.org/content/dam/gss/get-the-data/documents/stata/2022_stata.zip` | 2026-11-24 | Public download. Contains `GSS2022.dta` (release 7224 R3a) and codebook PDFs. |
| `raw/subpop-repo/` | Files from `github.com/josephJeesungSuh/subpop` at the commit in `COMMIT` | 2026-11-24 | OpinionQA group-level distributions (`opinionqa.csv`), refined question text for SubPOP-Eval and OpinionQA, parsed qkeys per dataset, subpopulation metadata, and steering prompts. |

## Derived (stages in `dvc.yaml`)

| Path | Stage | Contents |
|---|---|---|
| `interim/subpop/` | `extract_raw` | The SubPOP repo's `data/` layout: `subpop-train/ATP W{n}.sav` (89 files: the 53 SubPOP waves plus 36 newer ones), `subpop-eval/GSS2022.dta`, `opinionqa/processed/`, `subpopulation_metadata/`. |
| `processed/items.parquet` | `items` | One row per ATP or GSS question (key: survey, wave, qkey): raw label, stem, item, cleaned text, options with kinds (substantive, dk, refused, na), ordinal flag and positions (from `ordinal_sets.yaml`), universe, `keep` and `drop_reasons`. |
| `processed/shares.parquet` | `shares` | One row per (survey, wave, qkey, group_id): weighted shares over all options, substantive shares, n, Kish n_eff, bootstrap SE per option, noise floors (`floor_tvd`, `floor_tvd_sub`, `floor_wd_sub`), `n_boot_nonempty`, and a `usable` flag (n_eff ≥ 100). Every cell with at least one respondent is stored; no sample-size filter is applied. |
| `processed/groups.parquet` | `shares` | One row per group: attributes, levels, whether it is one of SubPOP's 22. |
| `interim/bootstrap/{ATP_W{n},GSS_2022}.parquet` | `shares` | Multinomial resample counts per respondent (columns `r000`–`r199`), to rebuild replicate shares for any cell. |
| `processed/item_splits.parquet` | `splits` | Per kept item: question family, merged component, stem split, time split, repeat flags, protocol A role, protocol B training flag. |
| `processed/predictions/baselines/{model}__{train_set}.parquet` | `baselines` | Per cell: predicted substantive shares and non-substantive share from each reference baseline. Private: no observed shares, but kept with them. |
| `processed/features/{questions,options,groups}.parquet` | `features` | Frozen-encoder embeddings (`emb`) of question text, distinct answer labels and group descriptions. |
| `processed/predictions/rung2/{variant}__{train_set}.parquet` | `rung2@...` | Share-head predictions for every stored cell, same layout as the baselines. |
| `models/rung2/{variant}__{train_set}.pt` | `rung2@...` | Share-head weights (no embedding tables). May be published. |
| `processed/scores.parquet` | `scores` | Per (cell, model, training set): TVD, KL, WD (ordered items), excess TVD and WD over the noise floor, non-substantive error. Private: errors against observed shares. |
| `processed/group_splits.parquet` | `splits` | Per group: protocol B role (train, val, test) and kind (seen, held-out attribute, held-out level, intersection). |

Shares and replicate counts are derived from the Pew microdata and fall under the same rule: never public. `results/splits/` holds counts only.

Still to do: SubPOP's Step 1 (LLM-refined ATP text) is replaced by rule-based cleanup for now; see `docs/notes/data-pipeline.md`.
