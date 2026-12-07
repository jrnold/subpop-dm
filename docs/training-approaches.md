# Approaches to training a share-predicting decision model on SubPOP

Written 2026-11-27. Builds on `training-shares.md`, which covers the loss,
Unsloth's soft targets, and evaluation. This note picks an approach and a place
to run it.

## Recommendation

Build the targets locally first. Then work up a ladder of approaches, each one
cheaper than the next and each one the baseline for the rung above it.

1. Marginal shares and a covariate logit (CPU, minutes).
2. A head trained on frozen backbone features (Kaggle T4, about an hour).
3. A fine-tuned decision model on soft targets (Kaggle T4 or Colab L4, from
   under an hour to a few hours). Start with DecisionFormer, first on
   ModernBERT and then with LoRA on Qwen3.5-0.8B or 4B. Run Unsloth's
   `FastDecisionModel` once as a comparison, because its head attends across a
   subpopulation's questions.

Stop at the rung where the error reaches the sampling noise floor, or where the
next rung stops helping. The HF `Trainer` route (Option B in
`training-shares.md`) is the fallback if exact n-weighting turns out to matter
and row duplication doesn't approximate it well enough.

## Size of the problem

SubPOP-Train has about 3,362 questions and 70K (subpopulation, question) cells:
53 waves × 22 subpopulations, with roughly 60 questions per subpopulation per
wave. Adding the 36 newer waves takes it to about 89 waves.

- One Unsloth record is one subpopulation × one wave, up to 64 questions, so
  there are about 1,200 records (about 2,000 with the new waves).
- At about 100 tokens per question with its options, a record is about 6K
  tokens. An epoch is then about 7M tokens (12M with the new waves).
- A 4B backbone with QLoRA on one T4 runs at very roughly 1–2K tokens/s, so an
  epoch takes about 1–2 hours. A 0.8B backbone is several times faster.

These are estimates to check with a one-batch timing run, not measurements.

## Rung 0: build the targets (local, CPU)

Nothing here needs a GPU, and the Pew microdata never has to leave this machine.

- Add a DVC stage `shares` that reads `data/interim/subpop/subpop-train/*.sav`
  and writes `data/processed/shares.parquet`. One row is (wave, qkey,
  subpopulation, option, weighted share, n, effective n).
- Use SubPOP's `generate_distribution.py` logic for the 22 subpopulations, or
  reimplement it with DuckDB on the pyreadstat output.
- Skip SubPOP's Step 1 (LLM question refinement). Use Pew's original wording
  from the .sav variable labels. This costs no API money. The refined text for
  SubPOP-Eval and OpinionQA is already in the repo files, so those evals can use
  it.
- Keep refused and "Don't know" as their own shares rather than dropping them.
  SubPOP's `opinionqa.csv` drops "Refused", renormalizes the rest, and reports
  `refusal_rate` separately. Keeping the raw shares lets the custom head model
  non-substantive answers, and they can still be renormalized to compare with
  SubPOP.
- Drop skip-logic cases (respondents never asked the item) from n. They are
  not responses. Check how each wave codes them, usually system-missing versus
  99 for refused.

The model then trains on `shares.parquet`, a few MB of aggregates. That is
still data derived from Pew's licensed files, so it never goes public
(`notes/pew-license.md`).

## Rung 1: baselines (CPU)

- The marginal shares for each item across all respondents.
- A multinomial logit (or ordered logit) of the answer on subpopulation
  covariates, fitted per item. This is the bar a text model must clear on items
  it has seen.
- Neither generalizes to unseen questions. That is the point of rungs 2 and 3,
  so evaluate them on held-out questions, where the marginal is only available
  as an oracle reference.

## Rung 2: frozen backbone, trained head

The cheapest text model. Run the backbone once, cache its features, and train
only a small head.

- Embed each question with its options, and each subpopulation's steering
  prompt, with a frozen LM (for example the last-token or mean-pooled hidden
  state of Qwen3.5-0.8B or 4B).
- Cache the features to parquet. One pass over about 3,400 questions and 22
  prompts takes minutes on a T4.
- Train a small head on the cached features: option score = f(question,
  option, subpopulation), softmaxed over options. Use the n-weighted soft cross
  entropy from `training-shares.md`.
- Because the backbone is frozen, the head trains in seconds per epoch, even on
  CPU. Exact weights, ordinal terms and calibration are easy to add.
- FunDM ([arXiv 2610.17175](https://arxiv.org/pdf/2610.17175)) builds decision
  models from frozen LMs, so it is worth reading before building this.

What it gives up: the backbone can't adapt to the survey domain, and there is
no attention across a subpopulation's other answers unless the head adds it.

## Rung 3: Unsloth `FastDecisionModel`

The setup in `training-shares.md` Option A: LoRA on the backbone, a Clef
`JointSchemaHead`, and soft targets via `gold[q]["probabilities"]`.

- It fits SubPOP's shape well. One record is a subpopulation answering many
  questions at once, and the head attends across them.
- It scores options by their wording, so it handles unseen items and option
  sets.
- Known gaps (see `training-shares.md`): no sample weights, so duplicate rows
  in proportion to effective n. Keep `label_smoothing = 0`. Don't use the
  built-in `calibrate` or ECE.
- Start with a 0.8B or 4B backbone in 4-bit on a T4. Unsloth's docs and the
  DecisionFairy-4B model card show this size working.

## Rung 3 alternative: DecisionFormer

FrontiersMind's DecisionFormer is a training and serving library for decision
models: [blog post](https://huggingface.co/blog/FrontiersMind/decisionformer)
(2026-10-26), [code](https://github.com/FrontiersMindAI/decisionformer),
Apache 2.0, `pip install decisionformer`. It is built on transformers, peft and
bitsandbytes, not on Unsloth or TRL. These notes come from the blog post only,
not from the repo source.

What fits SubPOP:

- **Soft targets are native.** A per-question `targets` field takes "soft
  labels such as vote shares", or `soft_target` in the flat one-question-per-row
  format.
- **Calibration is done properly.** A held-out calibration file is never
  trained on. One temperature per question type is fitted after training, and
  evaluation reports NLL, Brier and ECE, raw and calibrated. Check whether that
  temperature fit uses the soft targets or their argmax (Unsloth's uses one-hot).
- **There is an ordinal head** (cumulative link) for `score` questions, which
  suits Likert items. Whether it accepts soft targets isn't stated.
- **It supports encoder backbones** (ModernBERT, DeBERTa-v3) with an
  order-invariant `option_scoring` head. A ModernBERT-base model would train on
  a T4 in well under an hour, so it is a cheap middle rung between the frozen
  head and a 4B LoRA.
- **It falls back to fp16** when bf16 isn't available, so it runs on Kaggle's
  T4 and P100.
- **It has a `decisionformer compare` command** that does a paired bootstrap
  over a `family` field. Set `family` to the question (or wave) so splits and
  confidence intervals respect the grouping. The library also integrates with
  the Decision Index.

Gaps and differences from Unsloth:

- **No sample weights from the data.** The trainer multiplies each example's
  loss by `batch.weights`, but the collator sets them all to 1. See "Extending
  DecisionFormer" for the small patch.
- **One prompt per question.** The state (subpopulation) is re-encoded for every
  question, and there is no attention across a subpopulation's other answers.
  Unsloth's Clef head has that attention. Encoding the state once is on
  DecisionFormer's roadmap. Compute is similar either way: about 70K short
  prompts per epoch instead of about 1,200 long records.
- **The default decoder head reads option codes** (A, B, C at the last token).
  That makes option order matter, so shuffle options during training, or use
  `option_scoring`.
- **The soft-target loss is plain cross-entropy,** `-(targets *
  log_softmax(logits)).sum(-1)` per example (`losses.py`), optionally with label
  smoothing, a focal term or distillation. That equals KL plus a constant.
- **The built-in `ordinal` head doesn't fit SubPOP.** It has one global
  `num_levels` and one shared set of thresholds for every question, and it
  raises an error on a question with a different number of levels.
- **It needs transformers 5.20 or later and PyTorch 2.6 or later.** A Kaggle or
  Colab image may need upgrading first.
- **The post reports no survey or opinion results**, only MNLI.

On balance it is the stronger rung 3 tool for this project. It has native soft
targets, held-out calibration, an ordinal head, encoders and grouped bootstrap
comparisons. Unsloth stays worth one run, because its cross-question attention
may matter for subpopulations.

Related work:

- SubPOP's own method, an LLM fine-tuned on option-token probabilities, is the
  reference result ([arXiv 2502.16761](https://arxiv.org/abs/2502.16761)).
- [General Decision Models (arXiv 2610.03935)](https://arxiv.org/pdf/2610.03935)
  reports decision models predicting individual survey responses about as well
  as generative LLMs, at much lower cost.
- [Small Heads, Strong Decisions (arXiv 2611.15592)](https://arxiv.org/pdf/2611.15592)
  is a controlled study of typed-decision heads.

## Weighting and resampling

This revises the weighting advice in `training-shares.md`. Weights are
optional, and the lack of them in Unsloth and DecisionFormer is a minor gap.

- **Unweighted training is consistent.** Soft cross-entropy is linear in the
  target, so E[−Σ p̂ₖ log qₖ] = −Σ pₖ log qₖ. Noisy shares from small cells add
  variance, not bias. (Survey-weighted shares are only approximately unbiased.)
- **Weighting by n buys efficiency.** It also changes the estimand. Weighting
  by n fits the average respondent; leaving weights off fits the average cell,
  which matches a per-cell evaluation.
- **It probably matters little here.** SubPOP's groups are broad, so most cells
  have hundreds of respondents or more. Check the spread of `n_eff` in the
  shares table before deciding.

Resampling options:

1. **Redrawing targets** from Multinomial(n_eff, p̂) changes nothing in
   expectation, again by linearity. It only adds gradient noise, more of it
   for small cells. Don't.
2. **Sampling cells with probability ∝ min(n_eff, cap)**, keeping soft targets,
   gives the same expected gradient as the n-weighted loss. It needs no loss
   changes, so it works in any library by building each epoch's JSONL with
   replacement. Keep soft targets rather than sampling one-hot answers, which
   have the same expectation and more variance.
3. **Shrinking small cells with a Dirichlet posterior mean,**
   (α·m + n_eff·p̂) / (α + n_eff), with m the question's overall shares. This
   changes the target: small cells move toward m, large ones barely move. Use
   the mean, not posterior draws (draws add noise, by linearity). Choose α by
   marginal likelihood across cells, or simply set it to about 20–50.
4. **Bootstrapping respondents** within each wave, with survey weights, and
   recomputing every cell. Use it for evaluation error bars and the noise floor,
   not for training. It handles cells that share respondents (one person is in a
   party cell and an age cell) and design effects that √(p(1−p)/n) ignores.

Plan: train unweighted first, try option 2 with capped weights as a
comparison, use option 3 only if the smallest cells fit badly, and use option 4
for evaluation.

## A custom share head

A head that factors each answer into "substantive or not", then "which
substantive option". Ordered and unordered items differ only in how the second
level's logits are built.

### Three kinds of "N/A"

| Kind | Example | Treatment |
|---|---|---|
| Not asked (skip logic) | "Gun owners only" items | Not a response. Drop from n, don't model. |
| Refused, no answer | Pew's code 99 | Non-substantive slot with its own probability |
| Offered "Don't know / Not sure" | An option on the form | Non-substantive slot, scored from its wording |

### Structure

Inputs: a question vector h_q, a group vector h_g, and a vector e_k for each
option, pooled over the option's tokens. Pooling makes the head
order-invariant and handles any number of options K.

1. **Fusion:** z = MLP(h_q) ⊙ (1 + MLP(h_g)), a FiLM-style modulation of the
   question by the group.
2. **Non-substantive gate:** a softmax over [substantive, refused, DK, ...].
   The substantive bucket gets a logit from z, and each non-substantive slot
   gets one from MLP(z, e_j). Slots a question lacks are masked out.
3. **Substantive distribution:**
   - Nominal items: s_k = ⟨W e_k, z⟩ / √r.
   - Ordered items: s_k = a(z)·x_k + b(z)·x_k² + s_k^nominal, where x_k is the
     option's ordinal value (SubPOP's `ordinal` field), standardized within the
     question.
     - a moves the distribution along the scale. b sets its shape: b < 0 is
       peaked (consensus), b > 0 is U-shaped (polarization).
     - The nominal term stays as a residual, with an L2 penalty so the ordinal
       structure dominates.
   - Using the `ordinal` values handles cases like "No more or less safe" =
     1.5, an option listed third that sits between options 1 and 2.
4. **Output:** log q_k = log P(substantive) + log softmax(s)_k for substantive
   options, and log P(slot j) for non-substantive ones.

This is preferred over a cumulative-link head: it handles any K, uses the real
scale positions, and fits bimodal shares with one parameter.

```python
class ShareHead(nn.Module):
    def __init__(self, d, r=256):
        super().__init__()
        self.q, self.g, self.o = mlp(d, r), mlp(d, r), mlp(d, r)
        self.W = nn.Linear(r, r, bias=False)
        self.ord = nn.Linear(r, 2)  # a, b
        self.sub = nn.Linear(r, 1)  # logit of "substantive"
        self.ns = mlp(2 * r, 1)  # logit per non-substantive slot

    def forward(self, hq, hg, ho, x, is_ord, sub_mask, ns_mask):
        z = self.q(hq) * (1 + self.g(hg))  # [B, r]
        e = self.o(ho)  # [B, K, r]
        nom = (self.W(e) @ z.unsqueeze(-1)).squeeze(-1) / z.shape[-1] ** 0.5
        a, b = self.ord(z).unbind(-1)
        ordl = a[:, None] * x + b[:, None] * x**2
        s = torch.where(is_ord[:, None], ordl + nom, nom).masked_fill(~sub_mask, -inf)
        ns = self.ns(torch.cat([z[:, None].expand_as(e), e], -1)).squeeze(-1)
        ns = ns.masked_fill(~ns_mask, -inf)  # [B, K]
        bucket = torch.log_softmax(torch.cat([self.sub(z), ns], -1), -1)
        log_sub = bucket[:, :1] + torch.log_softmax(s, -1)
        return torch.where(sub_mask, log_sub, bucket[:, 1:])  # log q over all K slots
```

### Loss and evaluation

- **Main loss:** soft cross-entropy on the full distribution, −Σ pₖ log qₖ. It
  splits into a gate term plus a substantive term scaled by the observed
  substantive share, so high-refusal cells teach the substantive part less.
- **Ordered items:** add a ranked probability score on the substantive part,
  Σ(cumsum q − cumsum p)², with options sorted by x.
- **Regularization:** penalize the nominal residual on ordered items.
- **Reporting:** renormalized substantive metrics, comparable to SubPOP, kept
  separate from error on the non-substantive share.

### Efficiency

h_q and e_k don't depend on the group, so encode each question and its
options once (about 3,400 backbone passes) instead of once per group (about
70K), and let the group enter only through h_g. With a frozen backbone (rung
2) the head trains on CPU from cached features. With LoRA, a batch can be one
question with all 22 groups.

## Extending DecisionFormer

Read from the repo source (`main`, last pushed 2026-11-13): `registry.py`,
`heads.py`, `losses.py`, `poolers.py`, and parts of `trainer.py`, `data.py`,
`schema.py` and `model.py`. Nothing has been run yet.

### Without a fork

- **Heads:** subclass `decisionformer.heads.Head`, decorate it with
  `@HEADS.register("subpop_share")` (from `decisionformer.registry`), and name
  it in the YAML. `forward(pooled, batch, rows)` returns one logit per shown
  option. The batch also carries `option_keys`, `question_types` and
  `families`.
- **Returning log-probabilities works.** The loss applies `log_softmax` to the
  head's output, which leaves normalized log-probabilities unchanged. The
  built-in `ordinal` head relies on this, so the share head can return log q
  directly.
- **Poolers:** `@POOLERS.register(...)`. A pooler gets the full hidden states
  and the batch. One could return [decision token, option spans…] as a
  (B, 1+K, H) "option-level" tensor, giving the head both h_q and e_k. A head
  takes exactly one pooler, and their `level` must match.
- **Per-option metadata through option keys.** The batch doesn't pass record
  `meta` to the head, but it does pass option keys. Keys such as `"o:1.5"`
  (ordinal position) or `"ns:refused"` / `"ns:dk"` give the head positions and
  non-substantive flags with no code changes.
- **Prompt formats:** `decisionformer.register_format` is public.

### Needs a small patch

- **Sample weights.** The trainer computes `(per_example * batch.weights).sum()`
  and divides by the example count, but the collator sets every weight to 1 (0
  for padding). Reading a weight from the record into `Batch.weights` takes
  about 5 lines in `data.py` and `schema.py`. Scale weights to mean 1. Or skip
  the patch and use cell sampling (resampling option 2).
- **Extra loss terms.** `decision_loss` is fixed. RPS and the residual penalty
  need edits to `losses.py` and `trainer.py`. Cross-entropy alone fits the
  shares, so these can wait.
- **Loading plugins.** No config or CLI option for importing a plugin module
  turned up. Import the module before training and before loading a checkpoint,
  for example with a wrapper script that imports `subpop_heads` and then calls
  `decisionformer.train(...)`. Otherwise the saved head name won't resolve.
- **Encoding each question once** across groups isn't possible: every prompt
  contains the state. That would touch data and model code. It is on their
  roadmap.

### Plan

- Put the head and pooler in a module in this project that registers them.
- Patch weights and RPS through a thin fork, or a monkeypatch from the wrapper
  script, only when needed.
- Pin DecisionFormer to a commit in `pyproject.toml`. The head API isn't
  documented as stable.

## Where to train

| | Kaggle (free) | Colab free | Colab Pro |
|---|---|---|---|
| GPU | 1× P100 16 GB or 2× T4 | T4, when available | T4, L4, sometimes A100 |
| Budget | about 30 GPU h/week, resets weekly | unmetered, frequent disconnects | $9.99 for 100 compute units |
| Cost per hour | free | free | L4 ≈ 1.7 CU (~$0.17), A100 40 GB ≈ 5.4 CU (~$0.54) |
| Session | 9–12 h (sources differ) | short, idle timeouts | longer, still preemptible |
| Background runs | yes ("Save & Run All") | no | Pro+ only |

Figures come from third-party write-ups from 2026, not Kaggle's or Google's
docs. Check them in the account settings before planning around them.

- **Kaggle is the better default.** 30 free hours a week covers rungs 2 and 3
  several times over. Batch "Save & Run All" runs survive a closed browser.
  Unsloth publishes Kaggle T4 notebooks.
- **T4 and P100 have no bf16.** Train in fp16, or 4-bit with fp16 compute.
  Kaggle's 2× T4 doesn't help a single Unsloth run much. Use one GPU.
- **Colab Pro is the upgrade** if a 4B run on a T4 is too slow. An L4 at about
  $0.17/hour is cheap, and an A100 makes 16-bit LoRA possible.
- **Quota counts wall-clock time.** An idle notebook burns hours, so stop
  sessions when a run ends.

### Getting the data in without breaking the Pew license

The rule is in `notes/pew-license.md`: microdata and shares never go public,
private third-party storage is fine. Never publish a Kaggle dataset or
notebook output containing the .sav files or the shares table.

- **Preferred:** pull `shares.parquet` at runtime from the existing private
  bucket (your DVC remote, or a separate path written by the `shares`
  stage).
  - On Colab: `google.colab.auth.authenticate_user()`, then `gsutil cp` or
    `dvc pull`.
  - On Kaggle: the Google Cloud Services add-on, or a service-account key in
    Kaggle Secrets scoped to read only that path.
- **Also fine:** a private Kaggle dataset. It saves the GCS setup but adds a
  second copy to keep in sync with DVC.
- Keep notebooks private, and don't let outputs (predictions per subpopulation
  and question) get committed or published either.
- Write checkpoints and predictions back to the bucket during the run. Kaggle
  and Colab disks are wiped when the session ends.

## Next steps

1. Write the `shares` stage and its parquet output (CPU, local), keeping
   refused and DK shares and `n_eff`.
2. Fit the rung 1 baselines and record the noise floor per cell, using the
   respondent bootstrap.
3. Set up a private Kaggle notebook that pulls the shares from GCS, and time
   one batch of rung 2 and rung 3 on a T4.
4. Prototype the share head on cached frozen features (rung 2), then register
   it in DecisionFormer for rung 3.
5. Check SubPOP's loss and metric definitions before comparing numbers.
