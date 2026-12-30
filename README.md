# subpop

Results: aggregate scores are in [`results/`](results/).

![Code: MIT](https://img.shields.io/badge/code-MIT-blue)

**Status: finished.** Analysis complete; results fixed, not maintained.

> **Public copy.** This repo holds code, configs, notes and aggregate results only. The Pew ATP
> microdata, cell shares and per-cell predictions are not included and can't be published (see
> `docs/notes/pew-license.md`). Download the Pew waves yourself (see `data/README.md`) and run
> `dvc repro` to rebuild.

A partial, cheap replication of SubPOP ([Suh et al. 2025](https://arxiv.org/abs/2502.16761), [code](https://github.com/josephJeesungSuh/subpop)). Instead of fine-tuning an LLM, the plan is to train a decision model with a head that predicts response shares per subpopulation.

## Data

**DVC storage is a setting, not part of the repo.** `.dvc/config` names no remote. To cache and
share data and models, add your own, for example `dvc remote add -d storage gs://<your-bucket>/subpop`
(or `s3://...`, or a local path). Put credentials or a private URL in `.dvc/config.local`, which git
ignores. Without a remote, `dvc repro` still works from the raw downloads.

The data was curated following Option 2 of the SubPOP README, starting from raw survey responses. See `data/README.md` for sources and the Pew license limits.

```sh
dvc pull                 # only if you set up a remote that holds them
dvc repro extract_raw    # or rebuild data/interim/subpop/ from data/raw/
```

The Pew ATP zips can't be fetched by script. Each wave's dataset page needs a logged-in Pew account and a click through the license dialog. Chrome drops downloads that a script starts without a real click.

## Pipeline

```sh
uv sync
uv run dvc repro         # items -> shares -> splits -> split_report -> features -> baselines -> rung2 -> scores, ~15 min
uv run pytest
```

| Stage | Script | Output |
|---|---|---|
| `items` | `scripts/build_items.py` | `data/processed/items.parquet` |
| `shares` | `scripts/build_shares.py` | `data/processed/{shares,groups}.parquet`, `data/interim/bootstrap/` |
| `splits` | `scripts/build_splits.py` | `data/processed/{item,group}_splits.parquet` |
| `split_report` | `scripts/split_report.py` | `results/splits/*.csv` (counts only) |
| `baselines` | `scripts/run_baselines.py` | `data/processed/predictions/baselines/*.parquet` |
| `features` | `scripts/build_features.py` | `data/processed/features/*.parquet` (frozen-encoder embeddings) |
| `rung2@{text,topline}-{A,B}` | `scripts/train_rung2.py` | `data/processed/predictions/rung2/`, `data/models/rung2/`, `results/rung2/` (DVCLive curves) |
| `rung3_run@{small,medium,large}` (frozen) | `scripts/fetch_rung3.py` | `data/models/rung3/` (best DecisionFormer checkpoint), `data/interim/rung3/` (GSS predictions, metrics) |
| `rung3_predictions@{small,medium,large}` | `scripts/rung3_predictions.py` | `data/processed/predictions/rung3/*.parquet` |
| `scores` | `scripts/score.py` | `data/processed/scores.parquet` (private), `results/scores/summary.csv` (means only) |
| `group_decomposition` | `scripts/group_decomposition.py` | `results/scores/group_decomposition.csv`: GSS error split into average answer and group differences, each into direction and magnitude |
| `matrix_completion` | `scripts/matrix_completion.py` | `data/processed/predictions/matcomp/`: LLM-free group-difference baselines on the GSS target items (JRN-599) |
| `zeroshot_transfer@k{0,1,3,8}` (frozen) | `scripts/zeroshot_transfer.py` | `data/interim/zeroshot/*__transfer_k*.jsonl`: zero-shot Qwen3.8-27B with the topline and the group's shares on k context items (JRN-600; paid, about $0.2) |
| `zeroshot_transfer_predictions@k*` | `scripts/zeroshot_predictions.py` | `data/processed/predictions/zeroshot/qwen27b_transfer_k*__none.parquet` |
| `transfer_report` | `scripts/transfer_report.py` | `results/scores/transfer_target.csv`: every model on the target items, paired |
| `group_difference_breakdown` | `scripts/group_difference_breakdown.py` | `results/scores/group_difference_breakdown.csv`: group-difference index by topic, domain and grouping variable (JRN-601) |
| `group_decomposition_ce` | `scripts/group_decomposition_ce.py` | `results/scores/group_decomposition_ce.csv`: the same split of the GSS error under cross-entropy (KL), overall and by grouping variable |
| `topline_swap` | `scripts/topline_swap.py` | `results/scores/topline_swap.csv`: KL with each model's gaps between groups placed on the observed topline, and paired differences between models |
| `direction_magnitude` | `scripts/direction_magnitude.py` | `results/scores/direction_magnitude.csv`: direction and size of each model's gaps between groups, overall and by grouping variable, and paired changes from fine-tuning |
| `training_curves` | `scripts/training_curves.py` | `results/scores/dev_curves.csv`: held-out Pew cross-entropy during each fine-tune |

Rung 3 trains remotely (Kaggle, Colab), so `rung3_run` is
frozen: it copies a finished run from `~/data/subpop/` once, and `dvc repro` then skips it. To
bring in a new run, download it there, then `dvc unfreeze rung3_run@<run>`, `dvc repro
rung3_run@<run>`, `dvc freeze rung3_run@<run>`. On a first add, run `scripts/fetch_rung3.py` by hand
and `dvc commit -f rung3_run`: a frozen stage with no outputs fails instead of running.

Settings are in `params.yaml`. Design and findings are in `docs/notes/data-pipeline.md`, `docs/notes/baselines.md`, `docs/notes/rung2.md` and `docs/splits.md`.

A new model is scored by writing one parquet per (model, training set) under `data/processed/predictions/<family>/`, with the cell key, `model`, `train_set` (`A`, `B` or `none`), `pred` (substantive shares) and `pred_nonsub`, then running `dvc repro scores`.

## Ordinal positions

`ordinal_sets.yaml` codes every substantive option list with three or more options: `ordered`,
a position per label (null is off the scale), and `reviewed` once checked by hand. It is an
input to the `items` stage. To code lists that new waves add:

```sh
uv run python scripts/export_option_lists.py   # batches to ~/data/subpop/ordinal-coding/batches/
# code each batch into ~/data/subpop/ordinal-coding/coded/ (the prompt is in docs/notes/data-pipeline.md)
uv run python scripts/merge_ordinal_coding.py  # validate and merge; reviewed entries are kept
```

Review the entries still flagged `ambiguous: true, reviewed: false`, then `dvc repro`. A list
missing from the file has no scale, so its items get no WD.

## GSS topics and the context/target split

`gss_topics.yaml` codes the 132 GSS test items by topic, domain and expected partisan structure,
by hand. `scripts/build_transfer_split.py` turns it into `gss_transfer_split.yaml`, the split of
items into context and target for the group-level Set A/Set B protocol. The split was committed
before any model ran on it; regenerating it with a different topic file or seed changes the
experiment. Findings are in `docs/notes/transfer.md`.

## Wording experiments and demographic universes

`uv run python scripts/wording_variants.py` lists Pew's split-form wording experiments among the
kept items and measures how far apart the halves' answers are (output in `~/data/subpop/`, since
it derives from Pew microdata). `items.demographic_skip: true` in `params.yaml` brings back
skip-logic items with a demographic universe, with the universe stated in the text; it changes the
item set, so see `docs/notes/data-pipeline.md` before turning it on.

## Near-duplicate questions

`near_duplicates.yaml` lists pairs of ATP items (`survey:wave:qkey`) judged the same question
across families; the `splits` stage merges their families, so a reworded repeat never sits on
both sides of a split. To refresh it after the items or splits change:

```sh
uv run python scripts/export_dup_candidates.py   # candidate pairs to ~/data/subpop/near-dup/batches/
# judge each batch into ~/data/subpop/near-dup/judged/ (criteria in docs/notes/data-pipeline.md)
uv run python scripts/merge_near_duplicates.py   # validate and merge; reviewed pairs are kept
```

Merging can move items between stem splits and make new pairs relevant, so rerun the export
after `dvc repro splits` and judge only the pairs not seen before.

## Experiments

Experiments are tracked with DVC and DVCLive, with no server. The `scores` stage logs the headline
metrics on usable cells (TVD, KL, excess TVD, WD; Brier, cross-entropy, RPS and RIGN are in `summary.csv` too) to `results/scores/dvclive/metrics.json`, keyed
`<case>.<model>__<train_set>.<metric>`. Only means are logged, so the file can live in git.

```sh
uv run dvc exp run -S baselines.shift_eps=0.05      # a variant, without a commit
uv run dvc exp show --drop '.*' --keep 'Experiment|b_new_survey_test\..*\.kl$'
uv run dvc exp diff                                  # workspace against HEAD
uv run dvc exp branch <exp> <branch>                 # keep one; `dvc exp remove` drops it
uv run dvc exp push origin <exp>                     # share an experiment ref
```

Training scripts log curves with `dvclive.Live` (or `report_to="dvclive"` in the Hugging Face
Trainer). Inside a DVC stage, pass `dvcyaml=False, save_dvc_exp=False` and declare the metrics and
plots files in `dvc.yaml`; otherwise DVCLive edits `dvc.yaml` itself. Never log per-cell tables:
DVCLive's files are committed to git.

Gotchas:

- ATP W157 has no `QKEY`; its replicate file uses row numbers as respondent ids.
- W137 and W147 have only subsample weights, so all their items are dropped.
- DuckDB returns list columns with nulls as NumPy masked arrays, and `np.asarray` silently drops the mask. Use `cells._array`.
- Read GSS with `user_missing=True`, or "don't know" and "refused" become NaN along with "not asked".

## License

Code: MIT (`LICENSE`). The aggregate results are derived from Pew ATP data and are published
under the project's rule for Pew data in `docs/notes/pew-license.md`; the microdata itself is not
included.
