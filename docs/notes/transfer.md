# Group differences: transfer from other items, and where the models fail

Written 2026-12-06 for JRN-599 (matrix-completion baseline) and JRN-601 (breakdown by topic and
grouping variable); JRN-600 (the LLM version) is at the end. The motivating paper is Ku et al.
2026 (arXiv 2607.03091), who found that demographics alone add almost nothing to a model's
prediction of a respondent's answer and the signal is in the respondent's other attitudes.

On GSS only 8.5% of a uniform guess's error is in the group differences, and no model gets past
about 62 on the group-difference index.
Everything here is about that index (100 = perfect after noise, 0 = a group-blind answer).

## The split (fixed before any run)

`gss_topics.yaml` codes the 132 GSS test items into 19 topics, 8 domains and an a priori
partisan-salience level (high, medium, low), by hand from the question text. `scripts/
build_transfer_split.py` draws about a third of each topic's items as targets with a seeded
generator (44 targets, 88 context items); a topic's context items are the anchors for its
targets. Committed in 237bbca1, before any model was run on it. This is within-topic transfer by
design: the target has a related context item, which is the opposite of what `near_duplicates.yaml`
prevents across train and test.

## JRN-599: matrix-completion baseline

`scripts/matrix_completion.py`, method in `src/subpopdm/transfer.py`. A cell's departure is its
centered log-ratio to the topline. Three predictors, each trained on the other groups' cells and
seeing only the held-out group's context cells: ridge on the target's same-topic anchors, ridge on
all context items, and a rank-r completion of the groups x items matrix (rank 3, chosen on
pseudo-targets among the context items with no target cell visible).

Two hold-outs:

- `_group` hides only the predicted group. **This leaks through the topline**: the Overall
  shares include the group, so with a two-level attribute (sex) the other level's target answer
  and the topline pin its answer. Kept as an oracle, not as a result.
- `_attr` hides every group of the predicted group's attribute (both party groups, all three
  ideology groups, ...) on the target items. Use this one.

GSS target items, 628 usable cells, paired (95% intervals from resampling questions):

| Model | group-difference index | direction r | magnitude s | KL |
|---|---|---|---|---|
| topline | 0 | 0 | 0 | 0.021 |
| rung 3, 4B with topline | 72 (52 to 83) | 0.86 | 0.99 | 0.011 |
| rung 3, d3-27B | 67 (41 to 80) | 0.89 | 1.24 | 0.087 |
| rung 3, Qwen3.8-27B | 69 (48 to 80) | 0.89 | 1.20 | 0.090 |
| zero-shot 27B, verbalized | -29 (-109 to 13) | 0.50 | 1.24 | 0.096 |
| ridge on same-topic anchors, attribute held out | 76 (61 to 92) | 0.89 | 1.04 | 0.009 |
| ridge on all context items, attribute held out | **93 (88 to 97)** | 0.96 | 0.96 | 0.006 |
| low-rank, attribute held out | 90 (84 to 93) | 0.95 | 0.84 | 0.006 |
| ridge on all context items, group held out (leaks) | 98 (94 to 104) | 0.99 | 0.97 | 0.004 |

Readings:

- Conditioning on the other items could move the index a long way: ridge on all context items
  reaches 93 where the best LLM reaches 72. The same-topic anchors alone give 76, about where
  the topline-prompted 4B is; the rest comes from items outside the topic, which is the partisan
  structure the 22 groups share.
- **These baselines see other groups' answers to the target item, which an LLM prompt does not.**
  Read them as a bound on what conditioning on context items could add, not as a competitor. A
  baseline with no target-item information from any group would have to get each item's direction
  from somewhere (an LLM's knowledge, or ATP training data); that is JRN-600.
- Hiding the whole attribute costs 6 points against hiding the group (93 against 98), so the
  topline leak is real but small here.
- The average-answer index is at or above 100 for all three: with the topline given, the average
  answer is not the problem.
- Typically 12 to 16 groups per question are usable (the other SubPOP groups have too few GSS
  respondents), so the departure matrix is small and the low-rank fit is a 3-factor model of about
  14 rows.

## JRN-601: where the group differences are predicted

`scripts/group_difference_breakdown.py` slices the decomposition by topic, domain, a priori
salience, and grouping variable (and each crossed with the other); the table is
`results/scores/group_difference_breakdown.csv`. Models: topline, topline-prompted 4B, d3-27B,
Qwen3.8-27B, zero-shot 27B verbalized, all on the same cells. Within a grouping variable the
"groups" are its usable levels, so a two-level attribute is one contrast; the CSV carries
`n_questions` and `n_groups`. Topic cells have 2 to 17 items and the intervals say so.

By a priori salience (all 22 groups, group-difference index; d3-27B / topline-prompted 4B):

| Expected partisan structure | items | d3-27B | 4B + topline | share of error in differences |
|---|---|---|---|---|
| high | 53 | 73 | 73 (61 to 81) | 0.10 |
| medium | 45 | 41 | 37 (-1 to 63) | 0.11 |
| low | 33 | 58 | 50 (17 to 70) | 0.04 |

The prediction (high above low) holds only at the top: high is clearly better than medium, but
low is not worse than medium, and the medium cell is pulled down by civil liberties and gender.

By grouping variable, all items (d3-27B / 4B + topline):

| Groups | d3-27B | 4B + topline |
|---|---|---|
| party (2 groups) | 81 | 75 |
| ideology (3) | 74 | 67 |
| party and ideology together (5) | 78 | 72 |
| other demographics (11) | 40 | 41 |
| race | 63 | 59 |
| income | 67 | 39 |
| education | 54 | 46 |
| sex | 53 | 13 |
| religion (2) | 33 | 56 |

- The models capture party and ideology differences much better than the other demographic
  differences (78 against 40). On items where partisanship is expected to matter the gap is
  larger: 84 against 37 (d3-27B, high-salience items; party/ideology against other groups).
- **The overshoot is in religion and the non-political demographics**: the fine-tunes' magnitude
  s is 1.55 to 1.63 on the two religion groups (Atheist against Protestant) and 1.35 to 1.40 on
  the other demographics, against 1.08 to 1.11 for party and ideology (0.88 for the 4B). The overall s of 1.18 to
  1.24 is that, averaged over groups. The 4B with the topline overshoots less (1.26 and 1.17).
- Topic cells that fail: civil liberties (index -200 to -506) and work (-42 to -51) are the
  clear ones, and gender is near 0. In civil liberties and work the groups differ little (2 to 3% of
  the error is in the differences), so the noise-corrected denominator is small and the index is
  unstable (civil liberties' interval runs to -1,871); read these as "no signal to find" more than as
  large errors. Topics where the models do best are abortion (86 to 91), economic standing (77 to
  82), spending (71 to 76), vote (78 to 86), and sexual morality (38 to 74, with the 4B best).
- The zero-shot 27B asked for percentages scores below 0 on most topics (its index overall is
  -24), so it is worse at group differences than a group-blind answer.

Caveats: the salience levels are my own coding, made before looking at results but still a
judgment; 132 items and 5 to 16 groups per question means most topic and attribute cells have wide
intervals; the topline-prompted 4B is fitted per cell, the d3 and 27B models are not given the
topline, so their average answers are worse (73 and 71) and the group-difference comparison is
between models that do different jobs.

## JRN-600: group-level Set A/Set B protocol (zero-shot)

`scripts/zeroshot_transfer.py`; Qwen3.8-27B, pinned to one provider, temperature 0, asked for the
group's percentages as in the verbalized baseline. The prompt holds the group (SubPOP's steering
pair), the target item's topline, and the group's observed GSS shares on k context items, k = 0, 1,
3, 8 (the context items are the target's same-topic anchors first, in a fixed seeded order, then
other context items; a smaller k is a prefix of a larger one). The 44 target items and 629 cells
per condition are the split from 237bbca1, fixed before any run. About $0.19 in all (OpenRouter's
reported cost). It is zero-shot: no fine-tune with context-item shares in the prompt was run,
which needs Kaggle or Colab hours and is the next step if this is worth pursuing.

Group-difference index on the target items, 624 cells common to all the models below (95%
intervals from resampling questions; differences are paired, from the same draws):

| Model | group-difference index | direction r | average-answer index | KL |
|---|---|---|---|---|
| zero-shot verbalized, no topline (baseline) | -29 (-109 to 13) | 0.50 | 77 | 0.096 |
| + topline, k = 0 | -10 (-71 to 26) | 0.55 | 80 | 0.079 |
| + topline + 1 context item | **31** (-7 to 51) | 0.66 | 92 | 0.041 |
| + topline + 3 context items | 20 (-14 to 40) | 0.60 | 90 | 0.040 |
| + topline + 8 context items | 11 (-37 to 38) | 0.59 | 91 | 0.040 |
| fine-tuned 4B with the topline (rung 3) | 72 (52 to 83) | 0.86 | 100 | 0.011 |
| ridge on all context items, attribute held out (JRN-599) | 93 (88 to 97) | 0.96 | 100 | 0.006 |

Paired differences in the group-difference index:

- Topline alone (k = 0) against no topline: +19 (-10 to 59). It helps the average answer by 3
  points (-2 to 9) and nothing else is clear.
- One context item against none: **+41 (17 to 77)**; direction r +0.1 (0.0 to 0.2), average answer
  +11 (5 to 19). Three items: +29 (3 to 70). Eight items: +20 (-7 to 58).
- Eight against one: -20 (-52 to 8). More context didn't help; if anything the first same-topic
  anchor did most of the work and later items, which for most targets are other topics' items,
  added noise. (Every k = 1 prompt's context item is a same-topic anchor; at k = 8, 495 of 629
  prompts have five or more same-topic items and 128 have three or fewer.)
- The fine-tuned 4B with the topline is 41 points ahead of the best zero-shot condition (26 to
  66).

Readings:

- Conditioning on a group's answer to a related item moves the zero-shot model from "worse than a
  group-blind answer" (-29) to "better" (31), and the direction r from 0.50 to 0.66. The gain is
  real in the paired comparison but small against the gap to a fine-tuned model, which sees none of
  the group's other answers at all, only the topline.
- The group-level analogue of the Ku et al. result holds weakly: the signal is in the attitude
  answers, and a single related one carries most of it. The ablation they asked for (how many
  context items) is flat past one here, with wide intervals.
- Part of the gain at k >= 1 is in the average answer (80 to 91), not in the differences: the
  group's shares on a related item also tell the model where the whole population sits on the
  target. The index is 100 only when the average answer is right, so context items serve both ends.
- Which kind of transfer this measures: the context item is a same-topic, often same-stem item
  (the abortion circumstances, the confidence-in-institutions grid), so it is within-topic
  transfer given the group's observed answer. It is the reverse of what `near_duplicates.yaml`
  prevents between train and test; here the relatedness is the design.
- The model refuses sometimes: 17 of 629 requests at k = 0 and 6 at k = 1 at first, mostly
  "the provided data is inconsistent", and after one retry 3 and 1; those cells are absent for those
  conditions (626 and 628 of 629). A first prompt without "give your best estimate" refused 24% of
  requests at k = 1.

The comparison still to run is the fine-tuned version: DecisionFormer with the topline and the
group's shares on context items in the prompt, trained on ATP context/target structure within a
wave, then scored on these 44 targets. That is a Kaggle or Colab run (about 8 hours for the 4B), not
started.
