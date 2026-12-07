# Data pipeline: items, shares and splits

Written 2026-11-28. Steps 1–3 of the plan in `docs/subpop-v2-proposal.md`. The stages are in
`dvc.yaml`, the settings in `params.yaml`, and the code in `src/subpopdm/`.

## What exists now

| Table | Rows | Contents |
|---|---|---|
| `data/processed/items.parquet` | 9,133 (6,410 kept) | One row per ATP or GSS question: raw label, stem, item, cleaned text, options with kinds, universe, drop reasons |
| `data/processed/shares.parquet` | 591,288 cells | One row per (survey, wave, qkey, group): weighted shares over all options, substantive shares, n, Kish n_eff, per-option bootstrap SE, noise floors |
| `data/processed/groups.parquet` | 94 groups | Overall, every level of the 8 SubPOP attributes plus age, and party × age and race × education |
| `data/interim/bootstrap/*.parquet` | 86 files (85 ATP waves, GSS) | 200 multinomial resample counts per respondent, per wave, to rebuild any cell's replicate shares |
| `data/processed/item_splits.parquet`, `group_splits.parquet` | | Split assignments for protocols A and B |
| `results/splits/*.csv` | | Counts per case and leakage checks (counts only, safe for git) |

The full pipeline runs in about two minutes on a laptop: items 30 s, shares 90 s.

## Step 1: items

**Label formats.** Older waves label grids as `QKEY. stem    item` (four or more spaces).
Newer waves put the item first: `QKEY. item // stem`. Both are parsed. The cleaned text
removes the qkey, brackets, ellipses and ALL-CAPS emphasis, and joins grids as "stem? item" or
"stem: item". A word in capitals takes the casing it most often has mid-sentence elsewhere in
the labels: "NOT" and "YOUR" become "not" and "your", "REPUBLICAN" and "TRUMP’S" become
"Republican" and "Trump’s", and words never written any other way ("NATO", "COVID") are kept. 162 kept items have
labels cut at the 256-character limit.

**Option kinds.** Code 99 is refused (often labeled "Don't know/Refused/Web blank", so DK and
refusal can't always be separated). Explicit "Not sure" or "Don't know" options are DK, which
639 kept ATP items have. Both stay in the full distribution and are excluded from the substantive
shares.

**Universe.** Missing in ATP means "not asked", so the asked set tells us who the item was
for. A variable that predicts asked status with at least 99% purity is the universe variable:

| Universe | ATP items | Kept | Rule |
|---|---|---|---|
| all | 4,718 | 4,568 | asked of at least 98% |
| split_form | 1,591 | 1,579 | determined by `FORM_W{n}` or another randomization variable |
| random_unrecorded | 135 | 131 | no determining variable, and asked and not-asked look alike on age, party, education, gender and race (at most 4 points apart) |
| skip_logic | 1,997 | 0 | determined by an earlier answer or a demographic, recorded in `universe_var` and `universe_values` |
| unknown | 559 | 0 | none of the above |

Skip-logic items are dropped for now. Their universe is recorded, so the ones with a
demographic universe (for example `UNITEDREP` asked of Republicans) could come back with the
universe stated in the prompt.

**Other filters.** 2–10 substantive options, value labels present and covering every value,
no processing artifacts ("Response out of range"), no piped text ("you said ..."), not an
Annual Profile wave (W133, W150), and a `WEIGHT_W{n}` variable. W137 and W147 have only
subsample weights and are dropped entirely (225 items).

**Ordinal positions.** Coded per distinct substantive option list, not per item, in
`ordinal_sets.yaml` (2026-11-28). It replaces a wording rule that made errors (`FLOYDATTN_W68`
kept its neutral option at the end; `FLOYDDISC_W68`'s frequency scale wasn't flagged).

- All 934 lists with three or more options that kept ATP and GSS items use were exported
  (`scripts/export_option_lists.py`) with two example questions each, and coded by ten Claude
  Haiku agents: ordered or not, a position per option, null for an option off the scale, and an
  ambiguity flag. `scripts/merge_ordinal_coding.py` validates and merges them.
- The agents coded 814 lists as ordered and 120 as unordered (candidates, countries, sources,
  marital status), and flagged 75 as ambiguous. Two-option lists are ordered without coding;
  their WD equals their TVD.
- Review rule (2026-11-28): every ambiguous list is unordered, except two five-point scales
  with an off-scale "The president's gender doesn't matter" option. That turned 58 ordered lists
  unordered, among them "Top priority | Important but lower priority | Not too important |
  Should not be done" (60 items), the two-sided comparisons with an equal option, and lists
  ending in a volunteered "Depends". A follow-up search of unflagged lists for the same wording
  found 13; 11 were made unordered (two opposing answers plus "Neither/no opinion" or "Neither
  applies", and three "most think important | most think not important | a mix of views"
  lists). Two stay ordered: "Should be a top priority | ... | Should not be done" (9 items) and
  "Definitely should do this | ... | Definitely should not do this". The 60-item "Top priority |
  Important but lower priority | Not too important | Should not be done" list was then made
  ordered too (2026-11-29), so both priority scales match.
- Two-sided comparisons with an equal option: of the 11 flagged three-option ones, three are
  ordered with the equal option in the middle ("The Republican Party | The Democratic Party | No
  difference", "Mother better | Father better | About equal", "Favoring the Israelis too much |
  Favoring the Palestinians too much | Right balance"; 2026-11-29) and the rest unordered
  (in-person vs online, people vs programs, journalists vs not, and similar). Of the seven
  flagged four- and five-option ones, five are ordered with the last option off the scale (the
  Republican-to-Democratic agreement scale, "China / Canada / Mexico benefits more | The U.S.
  benefits more | Equally | Neither", and men's vs women's sports funding) and the two
  Spanish-vs-English language lists are unordered. Unflagged ones
  ("Liberals over conservatives | Conservatives over liberals | Both equally") are ordered;
  they were searched on 2026-12-06 (JRN-556), below.
- Search for unflagged two-sided lists (2026-12-06, JRN-556): the 742 ordered, not-hand-reviewed
  lists went to eight Claude Haiku agents (95 lists each, two example questions per list) with
  the question "is this a two-sided list, and is the equal or neutral option in the middle with
  the two sides at the ends?". They reported 144 two-sided lists, **none mis-ordered**; 31 were
  marked unsure (mostly three-option "more | less | about the same" lists, which agents split
  on: some counted them as two-sided, some as degree scales; either way they are coded
  [1, 3, 2]). A rule check over all ordered lists, with no agents, found no list with a "both",
  "equal", "same", "neither", or "no difference" option at an end of the scale except five degree
  scales where it belongs ("big difference | some difference | no difference", "stayed about the
  same" as the last of three, and similar). So `ordinal_sets.yaml` is unchanged. Not in scope but
  seen: two-sided lists coded unordered that could be ordered, such as "The Republican Party |
  The Democratic Party | Both parties about equally | Neither party in particular" (1 item) and
  "The federal government | State and local governments | Both | There should not be
  deportations" (1 item); both were left alone.
- Result: 755 lists ordered, 56 of them with an off-scale option ("Other", "I am not eligible",
  "Too early to tell"), whose WD is on the scale's options, renormalized.
- Checks: the non-trivial positions (mostly "more | less | about the same" with the middle
  moved) and the unordered lists were read in full. On GSS, the coding agrees with SubPOP's hand
  mapping on 62 of 85 lists; the rest differ because SubPOP numbers nominal lists (marital
  status, vote choice) 1..K, puts "Other" on the scale, or leaves "Depends" off it (as we now
  do), and in `nataid` SubPOP puts "About right" at an end, which looks wrong. We use our
  coding for GSS too.
- A list not in the file (a new wave) has no scale until it is coded.

**Comparison with SubPOP-Train.** Of SubPOP's 3,229 parsed qkeys, 3,217 are in the table (the
other 12 are `_REFUSED` and `_OTH` flags and a `DOV_` date, which we exclude). Our filters keep
2,934. Most of the rest are skip-logic items that SubPOP kept, such as party strength asked
only of partisans. SubPOP's own selection isn't consistent: it dropped some ask-all grids
(`INSTITUTIONS_*_W120`) and kept some split-form items.

**GSS.** The 133 SubPOP-Eval questions, with SubPOP's option lists (ordinal positions from `ordinal_sets.yaml`, not SubPOP's mapping).
`marhomo` isn't in the public 2022 file. Extended missing values are kept apart: `.d` is DK,
`.r`, `.n` and `.s` are refused, and `.i` (not asked) is missing.

## Step 2: shares

**Groups.** All levels of SubPOP's 8 attributes plus age (48 single groups including
Overall), and party × age and race × education (46 intersections). Level codes are checked
against the value labels on every wave, so a coding change fails the stage. Income uses
SubPOP's bands and its mapping from both income variables. GSS groups follow SubPOP's GSS
mapping, plus age, Midwest, West and Independent (party ID 2–4). GSS "Liberal" includes
"extremely liberal" (SubPOP's mapping), unlike ATP.

**Shares.** Survey-weighted over everyone who was asked and gave any coded answer, including
DK and refused. `shares_sub` renormalizes the substantive options, as SubPOP does. Every cell
with at least one respondent is stored (591,288); sample-size filters are left to whoever uses
the table. `usable` flags Kish n_eff of at least 100 (381,439 cells) but drops nothing. In tiny
cells some replicates draw nobody from the cell; `n_boot_nonempty` counts the ones that do, and
the floors and SEs are NaN when fewer than two do.

**Bootstrap.** 200 multinomial resamples of respondents per wave, seeded by wave. The whole wave
is resampled, so overlapping groups stay correlated. Weights are reused, not re-raked, so the
spread is somewhat understated. GSS is a clustered sample and the simple bootstrap ignores
that too.

**Noise floors.** Per cell, the mean distance between each replicate and the full-sample
shares: `floor_tvd` (all options), `floor_tvd_sub` (substantive options) and `floor_wd_sub`
(WD on the scale's options, renormalized, divided by the scale range). They scale as 1/√n_eff.

**SubPOP's lower bound.** SubPOP's Appendix D defines its bound the way we define the floor, but
in WD: the distance between the full-sample distribution and one bootstrap replicate, averaged
over questions. With the earlier positions, our GSS WD floor averaged 0.025 over SubPOP's 22
groups against its 0.033, a gap never explained. Exact reproduction isn't a goal.

## Step 3: splits

Protocol B has one training set: waves up to W154, question families in the train stem split,
and train-role groups. Every case is scored against the one model.

**Question families.** Grid items share a stem key (`INSTITUTIONS_a` → `INSTITUTIONS`), split
form variants share a family (`POLICE3F1`, `POLICE3F2`), and stems are already the same across
waves (the `_W{n}` suffix is stripped). Two kinds of repeat across families are merged into
one component, and components are split 80/10/10 by a seeded hash, so a repeated item lands on
the same side in every wave and counts as repeated in the new-wave test:

- Identical cleaned text and substantive options. Until 2026-11-29 the match included the
  refusal label, which Pew writes differently across waves ("Refused" vs "Don't
  know/Refused/Web blank"), so word-for-word repeats such as the W166 threat and Ukraine
  batteries were counted as novel new-wave items.
- Near-duplicates in `near_duplicates.yaml` (2026-11-29), described below.

**Near-duplicates.** Embedding similarity alone can't separate a reworded repeat from a
sibling in the same battery ("confidence in Netanyahu" vs "in Modi" scores 0.95 on our
ModernBERT embeddings, above SubPOP's 0.87), and paired-statement items share the generic text
"Which statement comes closer to your view?", so candidates were filtered and then judged:

- Candidates (`scripts/export_dup_candidates.py`): for each item that can leak (new-wave items,
  and training-wave items outside the train stem split), up to five training-wave items in
  another component (and another stem split) with cosine similarity of at least 0.90, the same
  number of substantive options, and similar option labels. 761 items, 2,407 pairs.
- Ten Claude Haiku agents judged each pair: the same question if answers to one would predict
  the other almost exactly (rewording, lead-ins, Twitter vs X, small option changes allowed; a
  different object, dimension or fact not). They found 236 pairs: 94 exact repeats (caught now
  by the refusal-label fix as well), 97 rewordings judged the same, and 45 unsure.
- Review: the 97 rewordings were read in full and hold up (admissions factors, COVID job
  ratings, Biden traits, reworded statement pairs). The 45 unsure were merged by rule: the same
  item before and after an election, "trust information from X" vs "trust the accuracy of
  political news from X", and close variants with a narrower or broader object ("ban TikTok"
  vs "ban TikTok, owned by a China-based company"). For a leakage check, over-merging only
  moves a few items to "repeated".
- The merge reshuffled 108 items' stem split, so a second round judged the 173 candidate pairs
  that became relevant (`batch_10`).

**Groups.**

| Role | Groups |
|---|---|
| train | Overall and the remaining levels of sex, education, region, party, ideology, race and religion |
| val | Income (all levels), Independent, Something else, Mormon, Orthodox, Buddhist |
| test | Age (all levels), Very liberal, Very conservative, Midwest, West, Some college, Associate's degree, Agnostic, Other religion, Nothing in particular |
| test (intersections) | Every party × age and race × education cell, never trained on |

At least two levels of each attribute are held out, so Overall plus the training levels pins
down only their sum, not either level (`results/splits/complements.csv`).

**Case sizes** (usable cells, from `results/splits/cases.csv`, which also counts all stored
cells):

| Case | Items | Usable cells | All stored cells |
|---|---|---|---|
| B: train | 4,078 | 85,268 | 101,361 |
| B: same wave, new questions (val / test) | 591 / 515 | 12,395 / 10,743 | 14,730 / 12,867 |
| B: same wave, new groups (val / test) | 4,078 | 47,051 / 48,826 | 73,387 / 52,845 |
| B: same wave, intersections (test) | 4,078 | 62,417 | 152,734 |
| B: new questions and new groups (test) | 515 | 14,004 | 26,159 |
| B: new wave (val, W155–W159) | 346 | 7,617 | 8,644 |
| B: new wave, novel / repeated items (test, W161–W169) | 526 / 222 | 11,111 / 4,584 | 12,646 / 5,238 |
| B: new survey (GSS 2022) | 132 | 3,212 | 6,336 |
| A: SubPOP-Train / SubPOP-Eval, SubPOP's 22 groups | 2,934 / 132 | 54,891 / 1,910 | 64,548 / 2,772 |

**Leakage checks** (`results/splits/leakage.csv`): no stem or merged family is on both sides
of the stem split. 222 of 748 new-wave test items repeat a training item and are scored
separately.

**Protocol A notes.** Only 20 of SubPOP's 22 groups have usable cells in the training waves:
Hindu and Muslim cells have n_eff well under 100 in every wave. On GSS only 16 of 22 do. With
all stored cells protocol A has 64,548 training cells, against SubPOP's nominal
3,229 × 22 = 71,038. OpinionQA isn't in this table; its distributions come from the repo's
`opinionqa.csv`.

## Skip-logic items, universes in the prompt, wording variants (2026-12-06, JRN-557)

**Skip-logic detector review.** A seeded sample of 40 of the 1,997 `skip_logic` items (20 whose
universe variable is a demographic `F_*`, 20 whose is an earlier answer or a flag), each read
against its question text and the universe variable's label and values. 38 are right: the item
is a follow-up to its universe variable ("How much of a reason ... you lean toward the
Democratic party?" asked of Democratic leaners; module flags such as `DOV_ASKIG_W144`;
`F_CITIZEN` for voting items; `F_GENDER` for "what it means to be a man"). The three W113 items
with `F_HISP = Yes` (abortion and religion "good or bad for society", "why a person is poor")
looked wrong but are right: W113 is a Hispanic oversample and these were asked only of Hispanic
respondents (asked in 3,029 of 3,029 Hispanic respondents and in none of the others). The two
misses:

- `CHILD_AGE_7_RECODE_W137` is asked of nobody (asked share 0.0, no universe values). 31 of
  the 1,997 have an asked share under 2%; they are near-empty variables, not universes.
- `SNSUSE_W111` has universe `XTABLET_W111 = Non-tablet HH` with asked share 0.98: the
  tablet households Pew provided are 2% of the wave, so the item is asked of everyone who could
  answer on the web survey and should count as `all`. 36 items have an `XTABLET` universe and 178
  of the 1,997 have an asked share of 0.90 or more; the 0.98 `ask_all_share` cut puts these on
  the wrong side when a technical flag removes a few percent.

The detector isn't wrong enough to change what is dropped. The 559 `unknown` items were not
reviewed.

**Universes in the prompt.** Behind `items.demographic_skip` (off; `params.yaml`), a skip-logic
item whose universe variable is an `F_*` demographic and whose asked share is at least 2% is kept
as universe `demographic_skip`, and its text starts with a sentence from the variable's label and
value labels ("Asked only of respondents whose marital status is Married or Living with a
partner."; for a yes/no variable, "whose answer to the citizenship question is Yes"; a
long list of values is replaced by "is not ..." when that is shorter, and the item stays dropped
if neither is short). A dry run over all the ATP waves, writing nothing: 261 items change universe,
**219 would be kept** (the other 42 lack a wave weight or fail another filter; 224 of the 282
demographic-universe skip-logic items were dropped for skip logic alone). They are mostly the W113 Hispanic
items, citizenship, religion, marital status, and party and party-lean follow-ups. With
the flag off `items.parquet` is byte-identical (md5 8041b37c). **Turning it on changes the item
set, so the splits, the shares and every model run after them; the frozen rung 3 runs were trained
without these items.** It is a decision, not a cleanup, and is left off. A group outside the
universe has no respondents in these items (no cell), so predictions for such groups would never
be scored; the sentence tells the model who the cell is about.

**Wording variants.** `scripts/wording_variants.py` lists the 34 kept items with `family_key` ≠
`stem_key`: 7 families, all from one wave each. Three are real wording experiments, with the same
options and the same grid rows in two random halves (9 matched pairs, the halves' Overall answers
compared as total variation distance, with the expected distance between two independent samples
as a noise floor):

| Family | Wave | Variants | Pairs | TVD | Noise floor | Excess |
|---|---|---|---|---|---|---|
| `POLICE3` | 120 | "police **in your community**" against "police **around the country**" | 4 | 0.15 | 0.023 | 0.13 |
| `TECHREG1` | 69 | content posted by "**elected officials**" against "**ordinary users**" | 1 | 0.07 | 0.025 | 0.04 |
| `ACCPTLW` | 127 | "law enforcement ... during a criminal investigation" against "... **where public safety is at risk**" | 4 | 0.04 | 0.023 | 0.01 |

The rest aren't rewordings: `HEALTHREC` (would you quarantine / how difficult would it be:
different options), `SMREMOVE` (different statements), `OSCAM_TYPESEL` (three different sets of
experiences) and `DIF` (see below). So there are three comparable experiments among 34 items, and
one of them (the community-against-country change) moves the answers by 0.13 TVD over noise. A
model that reads the question text should show it, so these are the first test cases for a
wording-robustness check. Per-pair numbers are Pew-derived, so they are in `~/data/subpop/wording_variants.csv`, not
in git.

Bug seen on the way, not fixed: `_family_keys` reads `DIFF1` and `DIFF2` (two different
questions, "how men and women compare" and "what the differences are based on") as form variants
`F1` and `F2` of root `DIF`. It only merges two families in the splits, which is conservative, but
the family name is wrong and `DIF` shows up as a "wording variant".

## Not done yet

- Review of the 559 `unknown`-universe items, and of the near-universal `skip_logic` items above.
- A decision on `items.demographic_skip` (it changes the item set).
- The wording experiments need a model check: do predictions for the two halves differ as the
  observed answers do?

## Appendix: ordinal coding prompt

Given to each Claude Haiku agent with one batch file (2026-11-28). The review rules above take
precedence where they differ.

> For every entry output `{"key", "ordered", "positions", "ambiguous", "note"}`, with positions
> one per label (a number or null).
>
> 1. ordered = true when the labels (ignoring off-scale options) form one scale with a natural
>    direction: degree, agreement, approval, favor/oppose, frequency, amount, likelihood,
>    quality, comparisons (more / same / less, too much / about right / too little), importance,
>    satisfaction, confidence, worry, numeric ranges, time spans, ordered sizes.
> 2. ordered = false for distinct categories with no single order (parties, people, places,
>    reasons, sources, policy options, mixed dimensions); positions all null.
> 3. Positions are integers 1, 2, 3, ... along the scale, keeping the survey's direction. A
>    middle or neutral option goes in the middle even if listed last: ["More", "Less", "About
>    the same"] -> [1, 3, 2].
> 4. Off-scale options inside an ordered list ("Other", "I am not eligible to vote", "Haven't
>    heard of it", "Does not apply to me") get null; the rest are numbered 1..m.
> 5. ambiguous = true when reasonable coders could disagree on whether the list is ordered,
>    where an option sits, or whether it is off the scale.
