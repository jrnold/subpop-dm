# Rung 2: share head on frozen text embeddings

Written 2026-11-28. Step 5 of the plan in `docs/subpop-v2-proposal.md`, run on a laptop (Apple
MPS), not Kaggle. Stages `features` and `rung2@{text,topline}-{A,B}`; code in
`src/subpopdm/rung2.py` and `scripts/train_rung2.py`. Numbers are from
`results/scores/summary.csv` (usable cells) and `results/rung2/*/metrics.json`.

## Bottom line

TVD and KL on every item, WD on ordered items (see `baselines.md`). The head itself treats
options as unordered.

- **Text alone doesn't predict new questions.** On new questions in the test split the text head
  ties the option-set mean (KL 0.170 against 0.169, TVD 0.209 against 0.216). Its new-question
  validation KL is best within the first three epochs (0.170) and gets worse after, while the
  new-group KL keeps falling: the head learns the training questions, not how text maps to
  answers. Its scores are also unstable: an earlier run, before the near-duplicate merge moved
  about 100 items between stem splits, had 0.157 on new questions and 0.302 on GSS (now 0.244).
  Frozen sentence embeddings with about 4,000 training questions carry little signal about how
  a new question's answers split.
- **Given the topline, the head beats the topline baseline on every Pew case.** On new questions
  (test) KL falls from 0.031 to 0.017 and excess TVD from 0.052 to 0.030. On intersections KL
  halves, 0.060 to 0.028. On novel new-wave items the gain is smaller (KL 0.026 to 0.022). So the
  embeddings do carry how groups depart from the overall answer on a question, if not the answer
  itself.
- **Neither variant transfers to GSS.** With the topline, the head ties or trails the topline
  baseline on GSS (KL 0.022 against 0.021 for set B, 0.031 against 0.022 for set A). Without it,
  KL is 0.279 (B) and 0.244 (A), no better than uniform (0.245). Fine-tuning a language model
  (rung 3) is the only route to SubPOP's own task.

## Model

Each option of a (question, group) cell gets a score from an MLP over the projected question,
option and group embeddings (256 dimensions each) and their pairwise and three-way products. A
softmax over the item's substantive options gives the predicted shares. Options are unordered
choices: the head sees no list position, so reordering an item's options reorders its
predictions and changes nothing else (`test_options_are_unordered`). A first version had forward
and reverse position embeddings; dropping them moved the text head on new questions from KL
0.183 to 0.157, but that is within the run-to-run variation seen since, and left the topline
head about the same. The `topline` variant adds the log of
the question's Overall share for each option as an input and as a residual, so with a zero MLP
it predicts the topline.

- **Encoder:** `nomic-ai/modernbert-embed-base` at a pinned revision, with Nomic's
  `classification: ` prefix, frozen. Inputs: the cleaned question text, each distinct answer label
  (3,339), and a description of each group ("Political party: Democrat; Age: 18-29"). Describing
  groups in text is what lets the model score held-out groups and intersections.
- **Loss:** soft cross-entropy against the observed substantive shares, unweighted, on cells with
  n_eff of at least 100. No ordinal terms.
- **Training:** AdamW, learning rate 10⁻³, weight decay 10⁻⁴, dropout 0.1, batch 512, up to 40
  epochs with patience 4. The topline variant drops Overall cells from training, since they're
  its input.
- **Early stopping (set B):** the equal-weight mean of KL on two validation cases, new questions
  (val) and new groups (val). A first run pooled the two sets, and since new-group cells are on
  seen questions and outnumber the others four to one, it picked models that memorized questions.
  Set A holds out SubPOP-Train items in the validation stem split.

| Run | Best epoch | Best validation KL |
|---|---|---|
| text, A | 0 | 0.179 |
| text, B | 2 | 0.108 (mean of 0.177 new questions, 0.040 new groups) |
| topline, A | 6 | 0.023 |
| topline, B | 11 | 0.018 |

## Results

Usable cells. Rung 2 rows use their own training set (A for protocol A cases, B for B).

KL:

| Case | Uniform | Option-set mean | Text head | Topline | Topline head |
|---|---|---|---|---|---|
| A: SubPOP-Eval (GSS) | 0.245 | 0.258 | 0.244 | 0.022 | 0.031 |
| B: same wave, new questions (test) | 0.204 | 0.169 | 0.170 | 0.031 | 0.017 |
| B: same wave, new groups (test) | 0.208 | 0.100 | 0.052 | 0.032 | 0.020 |
| B: same wave, intersections (test) | 0.247 | 0.131 | 0.068 | 0.060 | 0.028 |
| B: new questions and new groups (test) | 0.225 | 0.196 | 0.192 | 0.050 | 0.034 |
| B: new wave, novel items (test) | 0.223 | 0.241 | 0.220 | 0.026 | 0.022 |
| B: new wave, repeated items (test) | 0.208 | 0.115 | 0.078 | 0.032 | 0.015 |
| B: new survey (GSS) | 0.245 | 0.251 | 0.279 | 0.021 | 0.022 |

Excess TVD over the noise floor:

| Case | Uniform | Option-set mean | Text head | Topline | Topline head |
|---|---|---|---|---|---|
| A: SubPOP-Eval (GSS) | 0.249 | 0.255 | 0.226 | 0.038 | 0.047 |
| B: same wave, new questions (test) | 0.228 | 0.191 | 0.184 | 0.052 | 0.030 |
| B: same wave, new groups (test) | 0.228 | 0.129 | 0.084 | 0.048 | 0.039 |
| B: same wave, intersections (test) | 0.246 | 0.149 | 0.094 | 0.080 | 0.045 |
| B: new questions and new groups (test) | 0.234 | 0.201 | 0.192 | 0.067 | 0.053 |
| B: new wave, novel items (test) | 0.245 | 0.244 | 0.214 | 0.046 | 0.038 |
| B: new wave, repeated items (test) | 0.231 | 0.151 | 0.107 | 0.054 | 0.026 |
| B: new survey (GSS) | 0.246 | 0.249 | 0.233 | 0.033 | 0.034 |

WD on ordered items:

| Case | Uniform | Option-set mean | Text head | Topline | Topline head |
|---|---|---|---|---|---|
| A: SubPOP-Eval (GSS) | 0.198 | 0.204 | 0.171 | 0.052 | 0.058 |
| B: same wave, new questions (test) | 0.180 | 0.149 | 0.145 | 0.054 | 0.036 |
| B: same wave, new groups (test) | 0.184 | 0.115 | 0.077 | 0.052 | 0.044 |
| B: same wave, intersections (test) | 0.203 | 0.136 | 0.090 | 0.082 | 0.054 |
| B: new questions and new groups (test) | 0.190 | 0.162 | 0.156 | 0.069 | 0.057 |
| B: new wave, novel items (test) | 0.197 | 0.199 | 0.175 | 0.050 | 0.043 |
| B: new wave, repeated items (test) | 0.197 | 0.134 | 0.099 | 0.058 | 0.035 |
| B: new survey (GSS) | 0.194 | 0.197 | 0.184 | 0.047 | 0.046 |

## Next

- Rung 3 for the no-topline task: fine-tune the encoder (ModernBERT) or a small LLM, so the text
  representation itself can learn opinion direction.
- For the topline task, the cheap gains are probably regularization and ensembling; the GSS gap
  suggests the head learns ATP-specific patterns.
- The text head is overconfident out of domain (worse than uniform on GSS KL). Temperature
  scaling on validation would fix part of that.
