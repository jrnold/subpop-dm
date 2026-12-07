# Training a decision model on response shares

Notes from researching how to train a decision-model head to predict response
shares per subpopulation, the target in SubPOP. Most findings come from reading
Unsloth's source (`unslothai/unsloth`, `main`, commit `86a3efe`, 2026-11-27),
not from running it. Treat code paths and names as things to check before use.

## Setup

One training unit is a subpopulation answering a question. The target is the
weighted share choosing each option, not a single answer.

| SubPOP piece | Decision-model field |
|---|---|
| Subpopulation description (`steering_prompts.json`) | `state` |
| Survey items for that subpopulation (up to 64 per record) | `questions` |
| Item wording | `instructions` |
| Response options | `criteria` (choice) or ordered levels (score) |
| Weighted shares | `gold[q]["probabilities"]` |
| Effective sample size of the cell | weight (not supported natively; see below) |

## Loss

For unit *i* with observed shares p and predicted q:

    L = −Σᵢ wᵢ Σₖ p_ik log q_ik

- This equals KL(p‖q) plus a constant. With wᵢ = nᵢ it is the multinomial
  log-likelihood of the counts.
- Weight by effective n (Kish), not raw n. Small cells give noisy shares.
- If the model fits the large cells too closely, use a Dirichlet-multinomial
  likelihood or cap wᵢ.
- For ordered options, add a ranked probability score,
  Σₖ (cumsum(q) − cumsum(p))², or an ordinal penalty.

## Option A: Unsloth `FastDecisionModel` / `DecisionTrainer`

### Soft targets are supported

Each question's gold can be a dict of probabilities keyed by option id:

```python
rows = [
    {
        "state": "Adults aged 18-29 in the US who identify as Democrats",
        "questions": {
            "q1": {
                "type": "choice",
                "criteria": {
                    "a": "Very worried",
                    "b": "Somewhat worried",
                    "c": "Not too worried",
                    "d": "Not at all worried",
                },
                "instructions": "How worried are you about ...?",
            }
        },
        "gold": {"q1": {"probabilities": {"a": 0.31, "b": 0.42, "c": 0.19, "d": 0.08}}},
    }
]
items, report = FastDecisionModel.build_dataset(rows, tok, model)
```

- **Path:** row `gold` (or `answers`) → `_target_for` in
  `unsloth/models/_decision_common.py` → `item["targets"]` → the collator's
  `target` [questions, options] → `_decision_loss`.
- **Keys must be option ids:** `criteria` keys for `choice` (they are sorted),
  `"0"`…`"n-1"` for `score`, `"true"`/`"false"` for `noul`. For `noul` a single
  float under `"noul"` means P(true).
- **Cleaning:** negatives are set to 0 and the vector is renormalized.
  Non-finite values raise an error.
- **Rejected input:** a list, or keys that don't match the options, skips the
  question with "gold has no usable label or probabilities". Check `report`.
- **Label:** not needed. The argmax of the target is used for the accuracy
  metrics.

### Loss in the trainer

- **`_soft_cross_entropy`:** `-(target * log_softmax(masked logits)).sum(-1).mean()`.
- **`_decision_loss`:** adds `label_smoothing`, `brier_weight` and
  `ordinal_weight`.
  - The Brier and ordinal terms both use the soft target as a distribution.
  - The ordinal term is the expected |i−j| under the target.
- **Keep `label_smoothing = 0`** (the default). Otherwise it blurs the shares
  toward uniform.

### Gaps and workarounds

1. **No sample weights.** The loss is a plain mean over questions, so a cell
   with n = 40 counts as much as one with n = 4,000.
   - Easy fix: duplicate rows in proportion to effective n, or resample rows
     with probability ∝ n.
   - Exact fix: subclass `ClefDataCollator` to add a per-question weight. Then
     override `DecisionTrainer.compute_loss` to use
     `(w * per_question_ce).sum() / w.sum()`.
   - Map weights after `build_dataset` through `item["row"]`.
   - This override replaces the built-in loss, so Brier and ordinal terms must
     be added back by hand. It also relies on `pad_length` in
     `unsloth/models/_decision_fast.py`, which has not been read yet.
2. **Don't use `FastDecisionModel.calibrate` for shares.**
   - The Clef branch fits temperatures against one-hot targets. Its comment
     says soft targets made it underconfident.
   - It fits one global temperature (clamped to [0.05, 20]) by LBFGS.
   - It then fits per-type relative temperatures (clamped to [0.5, 5]), but
     only for types with at least 10 items.
   - Reported metrics are cross-fitted on two halves. The stored temperature is
     fit on all items.
   - `save_pretrained` folds T into the head weights.
   - Instead, fit one temperature yourself on held-out subpopulation-question
     cells. Use the soft-target cross-entropy weighted by n, on data not used
     for evaluation.
3. **The built-in ECE is not useful here.**
   - It is top-label ECE with 15 equal-width bins, pooled over all questions.
   - For `noul`, conf is max(P(true), P(false)).
   - It ignores everything except the top option.
4. **Options are sorted by key for `choice`.** Order the keys so sorting
   preserves the scale order if you want the ordinal term to make sense. Or use
   `score` for ordered items.
5. **Non-substantive options.** "Refused" or "Don't know" breaks an ordinal
   scale. Either drop them and renormalize, or keep the item as `choice` with
   no ordinal term.

### Head (Clef `JointSchemaHead`) in brief

- **Configuration:**
  - `decision_head="clef"` is the only head type.
  - `head_width` sets W. The default is 512, or 1024 if the backbone's H is at
    least 3072. Heads are W/64 and the feedforward is 4W.
  - `head_config` sets all of `hidden_size`, `width`, `routing_layers` (2),
    `layers` (4), `heads` and `feedforward`.
  - `head_init` warm-starts from a saved head.
  - `head_learning_rate` defaults to 1e-4.
- **Custom heads:** a custom `nn.Module` can replace `model.head` in memory.
  Save and reload break, because the loader rebuilds `JointSchemaHead` with
  `strict=True`.
- **Option scoring:** options are scored by their wording, so unseen items and
  option sets work.
- **Cross-question attention:** the decoder attends across questions within a
  record, so the subpopulation's other answers inform each prediction.
- **Logit:** prior + σ(gate) · joint.
  - The prior is the cosine between option-token embeddings and the
    question/global vector.
  - The joint term is the cosine between the decoded question field and the
    routed option, plus an MLP.
- **LoRA:** `get_peft_model` wraps only the backbone. The default is
  `target_modules="all-linear"` with r = 64, i.e. q/k/v/o and gate/up/down in
  every block.
  - The head is trained in full in fp32.
  - Untested: whether the vision tower of multimodal backbones (Qwen3.5,
    Gemma 4) is excluded.
- **Quantization:** `load_in_4bit=True` gives QLoRA. 16-bit LoRA is faster and
  avoids quantization error if memory allows.

## Option B: Hugging Face `Trainer` with a custom loss

There is no Hugging Face or TRL "decision model" trainer. The standard `Trainer`
with a custom `compute_loss` gives exact weights and full control.

```python
class ShareTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kw):
        p = inputs.pop("shares")  # [B, K], rows sum to 1
        w = inputs.pop("weight")  # [B], effective n
        logits = model(**inputs).logits
        logq = torch.log_softmax(logits.float(), -1)  # mask padded options to -inf first
        loss = -(w * (p * logq).sum(-1)).sum() / w.sum()
        return (loss, {"logits": logits}) if return_outputs else loss


args = TrainingArguments(..., remove_unused_columns=False)
```

- **`AutoModelForMultipleChoice`:** scores each (question + option) pair, then
  takes a softmax over options. Option sets can vary, as in Clef, but each item
  costs K forward passes.
- **`AutoModelForSequenceClassification`:** a fixed K-way head. Simplest when
  every unit answers the same item set.
- **LoRA:** use `peft` with `task_type="SEQ_CLS"` and
  `modules_to_save=["score"]` (or `"classifier"`). You can load the backbone
  with Unsloth's `FastModel` for speed.

| | Unsloth `DecisionTrainer` | HF `Trainer` + custom loss |
|---|---|---|
| Soft targets | built in | ~5 lines |
| Sample weights | no (duplicate rows) | yes |
| Many questions per prompt | up to 64, jointly | one item per pass |
| Custom head or loss | hard | full control |

Rule of thumb:

- Use Hugging Face when there are few fixed items and exact n-weighting
  matters.
- Use Unsloth when each unit answers many varied items. Duplicate rows in
  proportion to n as a stand-in for weights.

## Evaluation

- **Holdout:** hold out whole questions, ideally whole survey waves, plus
  whole subpopulations. Don't hold out random rows. SubPOP's eval split already
  uses different questions from training.
- **Metrics:**
  - n-weighted cross-entropy or KL against the shares
  - error in percentage points per option
  - RPS or 1-Wasserstein for ordinal items (check which metric SubPOP reports
    so results are comparable)
- **Calibration:** plot predicted vs. observed shares with equal-count bins,
  pooled over all options.
- **Noise floor:** a cell's sampling SE is √(p(1−p)/n_eff). Errors near it are
  as good as possible.
- **Baselines:**
  - the overall marginal shares for the item
  - a multinomial or ordered logit (or MRP) on subpopulation covariates
  - the untuned backbone with steering prompts
  - SubPOP's reported numbers
- **Leakage:** Pew ATP and OpinionQA items may be in the pretraining data. A
  recent wave (2024+) is a cleaner test.

## Open questions

- [ ] Read `_decision_fast.py` (`pad_length`) before writing the weighted
      `compute_loss`.
- [ ] Confirm which modules `_clef_peft_model` wraps for `unsloth/Qwen3.5-4B`,
      including whether the vision tower is excluded.
- [ ] Decide how to handle refusals and "don't know" before building targets.
- [ ] Check SubPOP's loss and metric definitions to match their evaluation.
