# Proposal: an updated SubPOP

Written 2026-11-27. Builds on `training-approaches.md` (models and compute),
`training-shares.md` (loss) and `splits.md` (SubPOP's protocol and leakage).

## Summary

SubPOP showed that training on survey response shares beats prompting by a
wide margin. Its protocol leaves four gaps:

- It never tests the four cases a survey designer meets: new questions in a
  seen wave, new groups in a seen wave, a new wave, and a new survey.
- Its newest data is from 2023, and its new-wave test runs backward in time.
- It drops refusals and has no "Don't know" handling.
- It needs an LLM fine-tune and a GPT-4o rewrite of the questions.

This proposal keeps SubPOP's task and metric so results stay comparable, and
changes five things:

1. **Data:** all 89 public ATP waves (W61–W169, to May 2025), with groups built
   from the microdata instead of a fixed list of 22.
2. **Targets:** full response distributions, including refused and "Don't
   know", with each cell's effective sample size.
3. **Splits:** the four out-of-sample cases, forward in time, with leakage
   controls.
4. **Model:** a decision model with a share head, trained on a free Kaggle GPU,
   instead of a 7B–70B LLM fine-tune.
5. **Scoring:** errors relative to each cell's sampling-noise floor, so cases
   and groups are comparable.

SubPOP's exact split stays as a replication protocol, so there is one number
directly comparable to its Table 1.

> **Decision, 2026-11-28:** exact reproduction isn't a goal. Protocol A stays as a case built
> from SubPOP's split, but its scores (TVD and KL) aren't meant to match Table 1.

## What changes from SubPOP

| | SubPOP | Proposed |
|---|---|---|
| ATP waves | 53 (W61–131) | 89 (W61–169) |
| Groups | 22 fixed, 8 attributes | All levels of those attributes, plus age and selected two-way intersections, with a minimum effective n |
| Question text | GPT-4o rewrite | Rule-based cleanup, raw text kept, LLM rewrite as a comparison |
| Targets | Substantive shares, refusals dropped | Full distribution, refused and DK separate, n and n_eff per cell |
| Ordinal info | Hand-made for OpinionQA | Derived from value codes, flagged for review |
| Model | LoRA fine-tune of 7B–70B LLMs on option-letter probabilities | Decision model with a share head (0.8B–4B backbone, or an encoder) |
| Validation | Not described | Built to match each test case |
| Tests | OpinionQA (older waves), GSS 2022, unseen groups on unseen questions | Four cases, forward in time, plus SubPOP's tests |
| Score | WD averaged over cells, bootstrap lower bound | WD and KL, excess over each cell's noise floor, per case |
| Compute | A100 80 GB | Kaggle T4 (free), Colab L4 if needed |

## 1. Data

### Surveys

- **ATP W61–W169** (89 waves, already downloaded). This is the training
  source and supplies the same-wave and new-wave tests.
- **GSS 2022** (already downloaded), the new-survey test, as in SubPOP.
- **Candidates for a second new-survey test**, none checked yet for license or
  fit: more GSS years, ANES 2020 or 2024, and the Cooperative Election Study,
  whose large samples would support small groups and intersections.
- OpinionQA (W26–W54, W82, W92) stays available through the repo's
  `opinionqa.csv` for the replication protocol.

### Questions

- Apply SubPOP's filters: at most 10 options, no redacted responses, no
  dependence on earlier answers.
- **Detect skip logic from the data.** An item that is system-missing for a
  large, non-random share of respondents was asked of a subset. Flag it and
  record its universe (for example "gun owners"). Keep it only if the universe
  can be stated in the prompt; otherwise drop it.
- Exclude demographic and profile variables (`F_*`) and the Annual Profile
  waves (W133, W150).
- Record grid stems (`_a`, `_b`, ... siblings) and repeated items across
  waves: same qkey base after stripping `_W{n}`, or text-embedding similarity of
  at least 0.87, SubPOP's threshold.

### Text

- Store the raw `.sav` label and a cleaned version: strip the qkey prefix,
  join stem and item as "stem: item", drop trailing ellipses that the options
  complete, and lowercase ALL-CAPS emphasis.
- Keep option labels as Pew wrote them, in their coded order.
- Comparison: an LLM rewrite with a small model (about 6,000 questions, a few
  dollars), run under the `paid-run` checklist.

### Groups

- All levels of SubPOP's 8 attributes (region, education, sex, race,
  income, party, ideology, religion), not only the 22 that SubPOP kept, plus age.
  Exact level counts depend on each wave's coding; harmonize them across waves.
- Selected two-way intersections, such as party × age and race × education,
  to test whether the model composes traits.
- Keep a cell only if its effective n is at least about 100. Store n and n_eff
  either way.
- Group descriptions use SubPOP's steering-prompt templates, so the same
  prompts work for groups never seen in training.

### Targets

One row per (wave, item, group):

- Survey-weighted shares for every option, including refused and DK.
- Substantive shares renormalized, for comparison with SubPOP.
- n, Kish n_eff, the ordinal position of each option, and a nominal or
  ordinal flag.
- Bootstrap replicates of the shares (respondents resampled within the wave)
  for noise floors and error bars.

### Ordinal positions

> **Decision, 2026-11-28:** positions are hand-coded per option list in `ordinal_sets.yaml`
> (agent-coded, ambiguous lists reviewed), for ATP and GSS alike. See `notes/data-pipeline.md`.
> The plan below is kept for the record.

- Default: Pew's value codes in order, with refused and DK excluded from the
  scale.
- Flag likely exceptions for review: middle options listed last ("No more or
  less safe", which SubPOP maps to 1.5), and unordered lists.
- Spot-check against OpinionQA's hand-made mapping, where items overlap.

## 2. Splits

Detailed in `splits.md`. In short:

| Case | Built from | Leakage control |
|---|---|---|
| Same wave, new questions | 10% of question stems in each training wave (another 10% for validation) | Grid siblings stay together |
| Same wave, new groups | Held-out attributes (age and one SubPOP attribute), new levels of seen attributes, some intersections | No complement plus Overall in training |
| New wave | Train ≤ W154, validate W155–W159, test W161–W169 (2025) | Novel and repeated items reported separately |
| New survey | GSS 2022, and later a second family | Groups mapped to the survey's own variables |
| Replication | SubPOP's train set, OpinionQA, SubPOP-Eval | As in the paper |

The new-wave test runs forward in time, and its waves are the least likely to
be in a backbone's pretraining data. Validation data is built the same way as
each test and is the only data used for tuning.

## 3. Tasks

1. **Group distribution** (SubPOP's task): predict the full distribution for a
   (question, group) pair.
2. **Topline given:** the same, but the overall distribution for the question
   is an input. Pew publishes toplines quickly, so predicting group
   breakdowns from them is a realistic use. It also separates "knows the topline"
   from "knows how groups differ".
3. **Trend:** for repeated items in the new-wave test, predict the new
   distribution given the same group's distribution in its last earlier wave. A
   persistence baseline is the bar.

## 4. Model

The ladder in `training-approaches.md`, with the share head from that note:

- **Rung 1:** overall shares and a covariate logit. These are baselines.
- **Rung 2:** a frozen backbone with cached features and the share head,
  trained on CPU or a T4 in minutes.
- **Rung 3:** DecisionFormer with the share head registered as a plugin, first
  on ModernBERT, then LoRA on Qwen3.5-0.8B or 4B. One Unsloth
  `FastDecisionModel` run for comparison, since its head attends across a
  group's questions.

The share head handles:

- non-substantive answers, through a gate for refused and DK;
- ordered items, with a location term and a shape term over the scale
  positions, so it can fit polarized U-shapes;
- any number of options.

Training is unweighted soft cross-entropy. Capped n-weighting by cell sampling
and Dirichlet shrinkage of small cells are run as comparisons.

## 5. Scoring

> **Decision, 2026-11-28:** TVD and KL on every item are the headline; WD (on the coded scale's
> options, renormalized) and excess WD are reported for ordered items.

For each case and for the replication protocol:

- **Main metric:** WD on the ordinal scale for ordered items, matching SubPOP,
  and KL for all items.
- **Excess over the noise floor:** WD minus the bootstrap WD of that cell
  (its sampling noise), averaged. Zero means "as good as a resample of the same
  survey". It makes small and large groups comparable, unlike raw WD.
- **SubPOP's relative improvement** over zero-shot prompting, per group, for
  comparison.
- Error on the non-substantive share, reported separately.
- **Steerability:** SubPOP's intergroup-disagreement heatmaps for held-out
  groups.
- Error bars from the respondent bootstrap. Grouped K-fold for rungs 1 and 2.

## 6. Release and license

The sharing rule is in `notes/pew-license.md`. In short:

- Release: code, qkey lists, cleaning rules, split definitions, group
  definitions, model code, model weights and aggregate metrics.
- Don't release: `.sav` files, shares, bootstrap replicates, or per-cell
  tables with observed shares.
- Private third-party storage is fine: the GCS bucket, a private Kaggle
  dataset, a private W&B project.
- A user rebuilds the data with their own Pew account, as with SubPOP's Option
  2.

## 7. Plan

| Step | Output | Compute |
|---|---|---|
| 1. Question parsing for all 89 waves | Item table: text, options, ordinal flag, universe, stem, repeat key | Local CPU |
| 2. `shares` DVC stage | Shares parquet with n_eff and bootstrap replicates | Local CPU |
| 3. Split definitions | Split table, leakage checks | Local CPU |
| 4. Rung 1 baselines and noise floors | First results for all four cases | Local CPU |
| 5. Rung 2 frozen features and share head | Main cheap result | Kaggle T4 |
| 6. Rung 3 DecisionFormer plugin | Fine-tuned result | Kaggle T4 or Colab L4 |
| 7. Replication protocol | Comparison with SubPOP's Table 1 | Kaggle T4 |
| 8. Write-up | Methodology with every run, split and metric | |

Steps 1–4 need no GPU and no API spend.

## Risks and open questions

- **Wave-to-wave coding changes.** Income bands, religion codes and party
  leaners change across waves, so harmonizing groups may take longer than
  planned.
- **Ordinal inference** from value codes will be wrong for some items. Its
  error rate needs measuring on the review sample.
- **Skip-logic detection** from missingness can misfire on items with high
  nonresponse. Spot-check the flagged items.
- **Small backbones** (0.8B–4B) may not carry enough knowledge of current
  affairs for new-wave items. SubPOP used 7B–70B. The comparison between rungs
  will show whether this matters.
- **Comparability.** Different text, a different model class and full
  distributions make protocol B's numbers incomparable to SubPOP's. The
  replication protocol has to carry that comparison alone.
- **ATP terms.** Pew's ATP-specific terms weren't found (`notes/pew-license.md`).
  The rule there is the project's reading until they are.
