# Reference baselines (rung 1)

Written 2026-11-28. Step 4 of the plan in `docs/subpop-v2-proposal.md`. Stages `baselines` and
`scores` in `dvc.yaml`; code in `src/subpopdm/baselines.py`, `cells.py` and `scripts/score.py`.
All numbers are from `results/scores/summary.csv`.

TVD and KL are the headline on every item. WD is reported for items on an ordered scale, using
the positions coded in `ordinal_sets.yaml` (`data-pipeline.md`), on the scale's options only:
90% to 97% of usable cells per case, two-option items included. An earlier version of this note
reported WD on positions from a wording rule; those numbers are superseded. Since 2026-11-29
the splits merge near-duplicate questions (`data-pipeline.md`), which moved 22 new-wave test
items from novel to repeated (504 and 244 items now); the baselines barely changed.

## Bottom line

- Knowing the question's overall distribution (the topline) gets most of the way. On SubPOP-Eval
  (GSS), the topline baseline has TVD 0.068 and KL 0.022 on usable cells, against 0.279 and 0.245
  for uniform. The topline isn't available to SubPOP's models, so this isn't their task.
- Without question text, little beats uniform on new questions. The option-set mean improves on
  uniform for new questions in the training waves (TVD 0.216 against 0.253), not on novel items
  in the new waves (0.267 against 0.268), and not at all on GSS (0.285 against 0.279), whose option
  labels mostly don't match ATP's.
- A group's average lean on a scale doesn't carry over to new questions. The per-group option-set
  mean and the topline shift fit training well but tie their pooled versions out of sample, since
  which way a group leans depends on the question.
- On repeated items in the new-wave test, last wave's group shares (persistence) lose to this
  wave's topline on every metric: excess TVD 0.076 against 0.054, KL 0.093 against 0.032,
  excess WD 0.058 against 0.044. With the old wording-rule positions and fewer items, WD had
  persistence ahead (0.032 against 0.043); that reading didn't survive the recoding.

## Baselines

Each predicts the substantive shares of a (question, group) cell. Training sets: B is protocol B's
training items and train-role groups, A is SubPOP-Train with SubPOP's 22 groups. Only cells with
n_eff of at least 100 enter a baseline's means.

| Baseline | Prediction | Uses the test item's own data |
|---|---|---|
| `uniform` | Equal shares | No |
| `optionset_mean` | Mean training distribution over items with the same option labels | No |
| `optionset_group_mean` | The same per group, falling back to `optionset_mean` for unseen groups | No |
| `topline` | The item's Overall shares | Yes (topline) |
| `topline_shift` | Topline times the group's mean ratio to Overall on training items with the same options (log scale, ε = 0.01) | Yes (topline) |
| `persistence` | The same group on the same question (base key and options) in the latest earlier wave | No (earlier waves only) |

`topline` and `topline_shift` belong to the "topline given" task. `persistence` exists only for
questions asked before: 75% of repeated-item cells, 7% to 37% elsewhere.

## Scoring

Per cell, on substantive shares: TVD, KL(observed ‖ predicted) with predictions smoothed by 10⁻⁴,
WD on the coded scale's options (renormalized, divided by the scale's range) for ordered items,
excess TVD and WD over the cell's noise floor, and the absolute error on the DK-plus-refused share. Means
are over cells, with standard errors clustered by item. Overall cells are left out, since
`topline` predicts them exactly. The headline filter is usable cells (n_eff ≥ 100);
`summary.csv` has all stored cells too.

## Results

Usable cells. Persistence covers only the cells whose question was asked before, so outside the
repeated-item case its column isn't comparable to the others.

Mean TVD:

| Case | Uniform | Option-set mean | Topline | Topline shift | Persistence |
|---|---|---|---|---|---|
| A: SubPOP-Eval (GSS) | 0.279 | 0.285 | 0.068 | 0.069 |  |
| B: same wave, new questions (test) | 0.253 | 0.216 | 0.077 | 0.079 | 0.086 |
| B: same wave, new groups (test) | 0.255 | 0.156 | 0.075 | 0.075 | 0.071 |
| B: same wave, intersections (test) | 0.280 | 0.184 | 0.115 | 0.115 | 0.082 |
| B: new questions and new groups (test) | 0.265 | 0.233 | 0.099 | 0.099 | 0.093 |
| B: new wave, novel items (test) | 0.268 | 0.267 | 0.069 | 0.072 | 0.095 |
| B: new wave, repeated items (test) | 0.253 | 0.174 | 0.077 | 0.075 | 0.100 |
| B: new survey (GSS) | 0.278 | 0.281 | 0.065 | 0.065 |  |

Mean excess TVD over the noise floor, same cells. Zero is as good as a resample of the survey.

| Case | Uniform | Option-set mean | Topline | Topline shift | Persistence |
|---|---|---|---|---|---|
| A: SubPOP-Eval (GSS) | 0.249 | 0.255 | 0.038 | 0.039 |  |
| B: same wave, new questions (test) | 0.228 | 0.191 | 0.052 | 0.055 | 0.060 |
| B: same wave, new groups (test) | 0.228 | 0.129 | 0.048 | 0.048 | 0.044 |
| B: same wave, intersections (test) | 0.246 | 0.149 | 0.080 | 0.080 | 0.049 |
| B: new questions and new groups (test) | 0.234 | 0.201 | 0.067 | 0.067 | 0.060 |
| B: new wave, novel items (test) | 0.245 | 0.244 | 0.046 | 0.049 | 0.069 |
| B: new wave, repeated items (test) | 0.231 | 0.151 | 0.054 | 0.052 | 0.076 |
| B: new survey (GSS) | 0.246 | 0.249 | 0.033 | 0.033 |  |

Mean KL:

| Case | Uniform | Option-set mean | Topline | Topline shift | Persistence |
|---|---|---|---|---|---|
| A: SubPOP-Eval (GSS) | 0.245 | 0.258 | 0.022 | 0.023 |  |
| B: same wave, new questions (test) | 0.204 | 0.169 | 0.031 | 0.039 | 0.041 |
| B: same wave, new groups (test) | 0.208 | 0.100 | 0.032 | 0.032 | 0.031 |
| B: same wave, intersections (test) | 0.247 | 0.131 | 0.060 | 0.060 | 0.045 |
| B: new questions and new groups (test) | 0.225 | 0.196 | 0.050 | 0.050 | 0.047 |
| B: new wave, novel items (test) | 0.223 | 0.241 | 0.026 | 0.032 | 0.051 |
| B: new wave, repeated items (test) | 0.208 | 0.115 | 0.032 | 0.037 | 0.093 |
| B: new survey (GSS) | 0.245 | 0.251 | 0.021 | 0.021 |  |

Mean WD on ordered items, same filter:

| Case | Uniform | Option-set mean | Topline | Topline shift | Persistence |
|---|---|---|---|---|---|
| A: SubPOP-Eval (GSS) | 0.198 | 0.204 | 0.052 | 0.052 |  |
| B: same wave, new questions (test) | 0.180 | 0.149 | 0.054 | 0.056 | 0.054 |
| B: same wave, new groups (test) | 0.184 | 0.115 | 0.052 | 0.052 | 0.046 |
| B: same wave, intersections (test) | 0.203 | 0.136 | 0.082 | 0.082 | 0.053 |
| B: new questions and new groups (test) | 0.190 | 0.162 | 0.069 | 0.069 | 0.058 |
| B: new wave, novel items (test) | 0.197 | 0.199 | 0.050 | 0.053 | 0.061 |
| B: new wave, repeated items (test) | 0.197 | 0.134 | 0.058 | 0.057 | 0.072 |
| B: new survey (GSS) | 0.194 | 0.197 | 0.047 | 0.047 |  |

Mean excess WD over the noise floor:

| Case | Uniform | Option-set mean | Topline | Topline shift | Persistence |
|---|---|---|---|---|---|
| A: SubPOP-Eval (GSS) | 0.178 | 0.185 | 0.032 | 0.033 |  |
| B: same wave, new questions (test) | 0.166 | 0.135 | 0.040 | 0.042 | 0.040 |
| B: same wave, new groups (test) | 0.169 | 0.100 | 0.037 | 0.037 | 0.031 |
| B: same wave, intersections (test) | 0.183 | 0.116 | 0.063 | 0.063 | 0.033 |
| B: new questions and new groups (test) | 0.172 | 0.144 | 0.051 | 0.051 | 0.040 |
| B: new wave, novel items (test) | 0.183 | 0.185 | 0.036 | 0.039 | 0.047 |
| B: new wave, repeated items (test) | 0.183 | 0.120 | 0.044 | 0.043 | 0.058 |
| B: new survey (GSS) | 0.174 | 0.177 | 0.026 | 0.026 |  |

Uniform's 0.198 on SubPOP-Eval is close to SubPOP's 0.208, though our positions for GSS are our
own coding, not SubPOP's mapping.

## Caveats

- Exact reproduction of SubPOP isn't a goal (decided 2026-11-28), so the lack of WD, and of a
  number comparable to its Table 1, is accepted. Protocol A remains as a split built from SubPOP's
  data, scored like every other case.
- Intersections are the hardest case for the topline (excess TVD 0.080): narrow groups sit
  furthest from Overall. Persistence does better there (0.049) on the cells it covers.
- The non-substantive share is predicted to within about 0.01 by the topline, and 0.02 to 0.035 by
  the option-set means.
