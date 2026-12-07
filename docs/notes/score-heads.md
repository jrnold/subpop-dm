# How decision models handle `score` questions

Written 2026-11-30. A survey of the likelihood and head that published Jev-style decision models
(state, question and options in; calibrated option probabilities out, in one forward pass) use
for `score` questions, the type for ordered rubric levels. It informs the survey head design in
`docs/training-approaches.md` ("A custom share head"). Sources are code first, then papers and
model cards; anything not read directly is marked.

## Bottom line

- **Every model checked treats score levels as an unordered categorical.** Levels become answer
  codes or options, a softmax gives their probabilities, and training is cross-entropy (sometimes
  plus Brier). None uses an ordinal likelihood. The order enters only in the output: the returned
  `score` is the expected level, and some confidences are distance-aware.
- **DecisionFormer's `ordinal` head is the only cumulative-link likelihood found**, and it has one
  global set of thresholds, a fixed number of levels, and one peak.
- **No study compares ordinal and categorical heads for score questions.** "Small Heads, Strong
  Decisions" tests five heads, all categorical, and adds "no ... ordinal term for score questions"
  (§4.4). The one ordinal-specific study, "More Choices, Fewer Decisions", finds categorical
  decision models underuse ordinal scales.

## Models

| Model | Source read | Head | Training loss for score | Returned score and confidence |
|---|---|---|---|---|
| DecisionFormer 0.2.0 | `heads.py`, `losses.py` | `code_readout` (default): softmax over code tokens. `ordinal`: cumulative logit, P(y > k) = σ(s − θ_k), shared thresholds | Soft cross-entropy | Expected level |
| Clef (Cloudflare; Unsloth's implementation) | `unsloth/models/decision.py` `_decision_loss` | Softmax over levels scored by their wording | Soft cross-entropy; optional `ordinal_weight` · Σᵢ Σⱼ pᵢ \|i − j\| tⱼ / (K − 1), off by default (`CLEF_RECIPE = {}`) | Not checked |
| AutoJev | github denis-pplx/autojev, `train.py` `targets()`, `model.py` `options()` | Levels are codes "0" to "n−1"; softmax over code logits | Soft cross-entropy, no ordinal term | Expected level |
| Jeff 1.1 ("Releasing the Inner Jev", arXiv 2610.17205) | Eq. 1, §4 "Training", Appendix B | Softmax over answer-letter logits | Cross-entropy against the soft target, one loss for every type; "no ... auxiliary losses" | Not checked |
| Decision 3.0 (`vllm-sr/d3`) | HF `d3_runtime.py`, `d3_format.py` | Score rewritten as a choice question, levels in order as codes; 255-way learned readout | Not published (inference-only code) | Expected level; confidence 1 − H(p)/ln n |
| Mapika/decider | GitHub `decider/systemone.py`, `train.py`, `MODEL_CARD.md` | Default "isolated levels": one yes/no row per level ("Does the proposed answer fit?"), P(yes) normalized across levels | Cross-entropy (with label smoothing), optional Brier; final stage cross-entropy plus KL to an earlier model; earlier stages RL | Expected level; confidence max(0, 1 − Σ pᵢ \|i − k\| / D), k the argmax, D the mean distance from the midpoint (described as TypeSafe's definition) |
| pplx-decider v1.3 (Perplexity) | HF `protocol.py`, README | Categorical readout over single-token codes | Not published | Expected level; same distance-aware confidence as decider |
| Nimble / this-that-model-1.0 (arXiv 2609.23886) | §3.1, §3.3 | Answer-slot hidden state projected onto label-token rows, softmax | Mix of cross-entropy and Brier (Eq. 7); no score-specific term found | Not stated |
| StartLux-Decision (arXiv 2610.17309) | Text search only | Not read | Cross-entropy stages, then RL with Brier/log rewards; "ordinal" never appears | Not read |
| Quyet 1.0 | HF README, `quyet_config.json` | Not stated | Not stated; per-type temperatures (score 1.316) | Expected level |
| TypeSafe Jev | Cloudflare model page | Closed | Unpublished ("Reinforcement Learning for Calibrated Decisions", no formal objective given) | Expected level (from the documented examples) |

## Studies

- **"Small Heads, Strong Decisions" (arXiv 2611.15592).** Compares cosine, joint-schema (Clef),
  bilinear-MLP, learned-letter and LM-letter heads: all categorical softmax, cross-entropy against
  soft targets (Eq. 5). Score data is HelpSteer2 and SST-5. Finds head complexity doesn't affect
  accuracy; no ordinal head is tested.
- **"More Choices, Fewer Decisions" (arXiv 2609.38827).** Across 40 datasets and nine models
  (Jev, KEV, StartLux), decisions "concentrate on fewer effective labels than the gold
  distribution" (Abstract): ordinal scale-utilization bias, stronger on ordinal than on nominal
  tasks and stronger on finer scales. Its mitigation (BA-LoRA: consistency, diversity and SVD
  regularizers) is not an ordinal likelihood.

## What this means here

- The overconfidence we see in untouched decision models on survey shares (d3-edge zero-shot KL
  0.463, worse than uniform) fits the scale-utilization finding: categorical
  models trained on single answers put too little mass on the levels around the mode.
- An ordinal or distance-aware treatment of score questions is untested in this literature, so the
  share head's position term (`training-approaches.md`) and a ranked-probability-score loss term
  would be new, not a replication. Clef's `ordinal_weight` term should not be used on soft
  targets: it is linear in the prediction, so it is minimized by a point mass at the target's
  median.

## Not verified

d3 and pplx-decider training objectives (unpublished; the Perplexity post didn't render);
d3-edge's code (file list identical to d3's); StartLux's architecture section; Quyet's code;
Lumma-fev-27B; the KEV family; Nimble's cross-entropy/Brier mixing weight; how decider builds the
training labels for isolated score rows.
