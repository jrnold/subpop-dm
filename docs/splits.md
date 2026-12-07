# Train, validation and test splits

Written 2026-11-27. Covers what the SubPOP paper does, why it rewrites
question text, and a split design for four out-of-sample cases: new questions
in a seen wave, new groups in a seen wave, a new wave, and a new survey.

## What SubPOP does

From Suh et al. (2025), [arXiv 2502.16761](https://arxiv.org/abs/2502.16761),
Sections 3–4 and Appendices A–C.

| Split | Data | What it tests |
|---|---|---|
| Train | SubPOP-Train: 3,229 questions from 53 ATP waves (W61–132, minus OpinionQA waves and waves missing demographics) × 22 groups | |
| Test: unseen topics | OpinionQA: about 500 questions from 14 ATP waves (W26–54, W82, W92) | Same survey family, other waves and topics |
| Test: new survey | SubPOP-Eval: 133 GSS 2022 questions | Different institution and methodology |
| Test: unseen groups | OpinionQA groups not among the 22 (all ages, Midwest, West, other education levels, very liberal or conservative, Independent, other religions) | New groups and new questions at once |

Details that matter for a replication:

- **Unit and loss.** One example is a (question, group) pair. The loss is
  forward KL between the observed and predicted shares, with LoRA (rank 8, on
  the q and v projections). Every group gets every training question, so each
  group has an equal number of examples.
- **Metric.** Wasserstein distance over the ordinal mapping, averaged over
  questions and groups. A uniform prediction gives the upper bound (0.178 on
  OpinionQA, 0.208 on SubPOP-Eval). A bootstrap of respondents gives the lower
  bound (0.031 and 0.033). Per-group results are reported as "relative
  improvement", the share of the gap between zero-shot and the lower bound that
  is closed.
- **Overlap check.** Question pairs across SubPOP-Train and OpinionQA with
  text-embedding cosine similarity of at least 0.87 were inspected as
  potentially identical (Appendix A.5). The threshold was chosen for recall.
- **No validation split is described.** The learning rate and batch size were
  picked "after evaluating possible combinations", and the paper doesn't say on
  which data. The only validation split mentioned is a 90/10 split of OpinionQA
  used to compare KL and WD as training losses.
- **No "same wave" tests and no forward-in-time test.** OpinionQA's waves are
  mostly older (2017–2019) than the training waves (2020–2023), so its "new
  wave" test runs backward in time. Every unseen-group result also involves
  unseen questions.
- **Data filters.** Dropped questions with more than 10 options, redacted
  responses, or dependence on earlier answers. GSS questions were also dropped
  if they could be inferred from group membership or were derived from other
  questions.

## Why SubPOP rewrites the questions

The paper says only that GPT-4o, with a few-shot prompt, refined the wording so
it was "well-suited for prompting the language models while making minimal
modifications". Comparing `original_qbody` with `refined_qbody` in the repo
files shows what changed:

- 405 of 494 OpinionQA questions and 70 of 133 GSS questions were changed.
- **Grid items are merged with their stem.** "How much health risk ... does
  eating each of the following have ...? Meat from animals ..." becomes one
  question about meat from animals.
- **Survey artifacts are removed:** lead-ins ("Now thinking about ..."),
  ellipses that the options complete, ALL-CAPS emphasis ("YOUR"), and
  interviewer scripts in GSS ("Now I'm going to read several statements").

The raw Pew labels in the `.sav` files look like this:
`PRIPRES_RA_W120. How much of a priority should each of the following be ...?
Addressing issues around race in this country`. That is the qkey, then the
stem, four spaces, and the item. Labels are capped at 256 characters, which
cuts off a few (2 of 142 in W70, 2 of 121 in W169).

What this means here:

- A decision model scores text, so it can learn the raw grid style. The real
  risk is a mismatch: training on raw labels while testing on SubPOP's refined
  OpinionQA and GSS text.
- **Option 1: raw text everywhere.** The repo files keep `original_qbody` for
  the test sets, so training and test text match.
- **Option 2: rule-based cleanup for everything.** Strip the qkey prefix, join
  stem and item as "stem: item", drop trailing ellipses, and lowercase
  ALL-CAPS words. Cheap and deterministic. I'd make this the default.
- **Option 3: rewrite with a small LLM, as SubPOP did.** About 6,000 questions
  with Haiku would cost a few dollars. Worth one run as a comparison, through
  the `paid-run` checklist.
- **Robustness check:** score the test sets with both raw and refined text.
  The difference measures wording sensitivity.

## Structure of the data

The splits have to respect a nested structure:

- **Survey family** (ATP, GSS) ⊃ **wave** (about 60 questions, one fielding
  period) ⊃ **question stem** (grid items `_a`, `_b`, ... share a stem) ⊃
  **item**, crossed with **group**.
- Groups overlap. One respondent is in a party cell, an age cell and a region
  cell, so cells within a wave are correlated.

Four sources of leakage follow from this structure:

1. **Grid siblings.** Items of one grid share a stem and are strongly
   correlated. Split by stem, not by qkey.
2. **Repeated items.** Pew asks the same items in many waves (presidential
   approval, priorities, trust in groups). A "new wave" test leaks if those items
   are in training. Detect them by qkey base (strip `_W{n}`) and by text
   embeddings (SubPOP's 0.87 cosine threshold), then report novel and repeated
   items separately.
3. **Complementary groups.** If Male and Overall are in training, Female's
   shares are nearly determined: p_F ≈ (p_all − w_M·p_M) / w_F. Hold out whole
   attributes, or levels whose complement isn't in training together with
   Overall.
4. **Pretraining contamination.** Pew toplines and crosstabs are published
   online. Waves fielded after the backbone's training cutoff are the clean
   test.

## Proposed design

Since we build cells from the microdata, we can make any group, including
ones SubPOP never had: age bands, Independents, intersections such as
"Democrats aged 18–29".

### The question × group matrix within training waves

Split question stems and groups independently, then evaluate the four blocks:

| | Seen groups | Held-out groups |
|---|---|---|
| **Seen stems** | train | **same wave, new groups** |
| **Held-out stems** | **same wave, new questions** | new questions and new groups |

- **Stems:** in every training wave, assign stems 80/10/10 to train,
  validation and test, stratified by wave. Grid siblings stay together.
- **Groups:** hold out whole attributes, for example Age (never in SubPOP's
  22) plus one of SubPOP's own attributes, such as Income. Also hold out new
  levels of seen attributes, such as Very liberal, Independent and Midwest, as
  SubPOP did. Add a few intersections to test composition.
- The held-out-group cells must never be trained on, in any wave.

### New wave: forward in time

- Order waves by field date. Train on waves up to W154, validate on W155–W159,
  and test on W161–W169 (2025, about 9 waves and about 500 questions).
- These waves are also the least likely to be in pretraining data.
- Split the results into novel and repeated items. For repeated items, add a
  persistence baseline: the same group's shares for that item in its most recent
  earlier wave. It is hard to beat on trend items.
- Keep OpinionQA as SubPOP's backward-in-time test, for comparability.

### New survey

- GSS 2022 (SubPOP-Eval, 133 questions), with the 22 groups mapped to GSS
  variables as SubPOP did.
- Later: more GSS years, or ANES, if a second new-survey test is needed. Not
  downloaded yet.

### Validation

Every choice that is tuned (early stopping, learning rate, temperature,
Dirichlet α, weight cap) uses validation data built the same way as the test
it targets: validation stems, the W155–W159 validation waves, and a validation
set of held-out groups. Test sets are scored once per model.

### Two protocols

- **Protocol A, replication.** SubPOP's split exactly: train on the 53 waves
  and their qkeys, test on OpinionQA and SubPOP-Eval, with WD on the ordinal
  mapping and the bootstrap lower bound. This gives numbers comparable to
  Table 1. Text style will differ unless the refined text is used for testing.
- **Protocol B, ours.** The design above, with all 89 waves.

### Cheap models get cross-validation

The rung 1 and rung 2 models (baselines and frozen-feature heads) train in
minutes, so run grouped K-fold for them: leave out waves, stems or attributes.
That gives error bars on the gaps between the cases. LLM fine-tunes get one
split.

## Other evaluation ideas

- **Topline given.** Pew publishes overall toplines quickly, so a practical
  task is predicting group breakdowns given the overall shares for a new
  question. Feed the overall distribution as input, or evaluate the group
  deviations from it. This separates "knows the topline" from "knows how groups
  differ".
- **New topic.** Cluster questions by embedding and hold out whole clusters.
  This is the purpose of SubPOP's OpinionQA test, done within one dataset.
- **Steerability.** SubPOP's intergroup-disagreement heatmaps check that the
  model conditions on the group and isn't just predicting the overall shares.
  Report them for held-out groups.

## Metrics for every case

> **Decision, 2026-11-28:** TVD and KL on every item; WD on ordered items from `ordinal_sets.yaml`.

- WD on the ordinal mapping, matching SubPOP, plus KL and percentage-point
  error per option.
- Uniform upper bound and bootstrap lower bound for each case, and SubPOP's
  relative improvement over zero-shot.
- Baselines: overall shares (an oracle on held-out questions), the covariate
  logit, and persistence for repeated items.
- Error bars from a respondent bootstrap within each wave.
