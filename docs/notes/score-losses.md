# Loss functions for `score` questions

Written 2026-11-30. The losses used, or worth using, for ordered rubric levels (`score`
questions) when the target is a distribution: here, a cell's observed answer shares. For which
published decision model uses which head and loss, see `score-heads.md`; for the survey head that
would use these losses, see `training-approaches.md` ("A custom share head").

## Bottom line

- **Use soft cross-entropy, optionally plus a ranked probability score (RPS) term.** Both are
  strictly proper, both are linear in the target (so noisy shares add variance but no bias), and
  RPS and its log-score counterpart, the ranked log score, are the proper terms here that use the
  order of the levels.
- **Don't use Clef's ordinal term or label smoothing** for share prediction. Neither is proper:
  the ordinal term pulls predictions toward the target's median level, and smoothing pulls them
  toward uniform.
- **A cumulative-link likelihood is proper but restrictive:** with one latent location it can't fit
  two-peaked (polarized) cells, so its minimizer is the closest one-peaked distribution, not the
  shares.

## Setup

For one question with K ordered levels, the model gives probabilities p = (p₁, …, p_K) and the
target is t (a one-hot label, or a cell's shares). F and G are the cumulative sums of p and t:
F_k = p₁ + … + p_k. A per-outcome score S(p, y) is **proper** if its expectation under any
distribution t, E_{y∼t} S(p, y), is minimized at p = t, and **strictly proper** if p = t is the
only minimizer. With soft targets, a training loss L(p, t) is that expectation, so properness is
the condition for training to aim at the true shares.

**Why it matters even with soft targets:** our shares are estimates t̂ from n respondents, with
E[t̂] = t. If L is linear in its target argument, E[L(p, t̂)] = L(p, t), so sampling noise adds
variance but doesn't move the optimum. Cross-entropy, Brier and RPS are linear in t up to terms
that don't involve p; a distance such as Σ|F_k − Ĝ_k| is not.

## The losses

| Loss | Formula (per question) | Proper? | Uses level order? | Used by |
|---|---|---|---|---|
| Soft cross-entropy (log score) | −Σ_k t_k log p_k | Strictly | No | Every model surveyed; our runs |
| Brier (quadratic score) | Σ_k (p_k − t_k)² | Strictly | No | Optional in Clef and decider (weight 0 by default); Nimble mixes it with cross-entropy (weight unpublished) |
| Cross-entropy + λ · Brier | sum of the two | Strictly, any λ ≥ 0 | No | As above |
| Label smoothing | cross-entropy against (1 − ε)t + ε · uniform | No: minimizer is the smoothed target | No | Optional in Clef, decider, DecisionFormer (0 by default in all three) |
| Clef ordinal term | λ_O Σ_i Σ_j p_i \|i − j\| t_j / (K − 1) | No: linear in p | Yes | Clef (`ordinal_weight`, 0 by default) |
| Cumulative link (ordered logit), fit by cross-entropy | p_k = σ(s − θ_{k−1}) − σ(s − θ_k) | The score is (log score); the model family is one-peaked | Yes, through the family | DecisionFormer `ordinal` head |
| Ranked probability score | Σ_k (F_k − G_k)² | Strictly | Yes | None surveyed |
| Cross-entropy + λ · RPS | sum of the two | Strictly, any λ ≥ 0 | Yes | None surveyed; proposed for the share head |
| Ranked log score (RIGN) | −Σ_{k<K} [G_k log F_k + (1 − G_k) log(1 − F_k)] | Strictly | Yes | None surveyed; the log-score counterpart of RPS |
| Cross-entropy + KL to a teacher | −log p_y on labelled rows; KL(q ‖ p) on replay rows | Proper for the labels; on replay rows the target is the teacher q, not the truth | No | decider's final stage; DecisionFormer `distill_alpha` |

## Notes on each

**Soft cross-entropy.** Its excess over the minimum is KL(t ‖ p), so training minimizes KL to the
shares, our headline metric. The gradient with respect to the logits is p − t, which never
saturates, so rare levels keep pulling. It is unbounded: near-zero probability on an observed level
costs a lot, which also makes it sensitive to the tails.

**Brier.** Bounded (at most 2 per question) and focused on the large probabilities. Its excess is
‖p − t‖². Its logit gradient, 2(diag(p) − ppᵀ)(p − t), shrinks as p saturates, so it adds a
bounded pull rather than driving the fit. Adding it to cross-entropy keeps the sum strictly proper;
the weight changes which errors are fixed first, not where the optimum is.

**Label smoothing.** Replaces t with (1 − ε)t + ε · uniform, so the minimizer is the smoothed
target. With share targets that means systematically underconfident predictions.

**Clef's ordinal term.** Per outcome, S(p, y) = Σ_i p_i |i − y| / (K − 1): the expected distance
of a draw from p to the observed level. It is linear in p, so on its own it is minimized by a point
mass on the level with the smallest expected distance d_i = Σ_j |i − j| t_j / (K − 1), the median
of t. Added to cross-entropy, p = t is no longer stationary unless all d_i are equal (for K = 2,
only when t = (0.5, 0.5)). With cross-entropy alone plus this term, the minimizer is

  p*_i ∝ t_i / (μ + λ_O d_i),

with μ set so p* sums to 1: mass moves from levels far from the target's bulk toward its median,
so predictions sharpen and compress toward the middle of the scale. This holds for hard labels
too, since properness is about the expectation over outcomes.

**Cumulative link.** The loss is the log score, so it is proper over all distributions the model
can represent. With one latent location per cell the family is one-peaked, so for a polarized cell
the minimizer is the closest one-peaked distribution in KL. In our data 7.5% of usable ordinal
cells with at least 3 levels have two peaks (a dip of at least 5 points). DecisionFormer's version
also shares one set of thresholds across all questions and requires one number of levels.

**Ranked probability score.** RPS = Σ_k (F_k − G_k)²: Brier applied to the cumulative shares, one
term per threshold "at or below level k". Its expected value against a sampled outcome is
Σ_k (F_k − G_k)² + Σ_k G_k (1 − G_k), so it is strictly proper and linear in the target. It
charges more for mass placed far from the observed levels, which is what Wasserstein distance (our
ordinal metric) measures. It needs only the order of the levels, not their spacing; a version
weighted by the gaps between scale positions would follow uneven spacing.

**Ranked log score (ranked ignorance score, RIGN).** The log score applied to the K − 1 cumulative
events "at or below level k", each scored as a yes-or-no forecast:

  RIGN = −Σ_{k=1}^{K−1} [G_k log F_k + (1 − G_k) log(1 − F_k)].

It is to the log score what RPS is to Brier:

| | Ignores order | Uses order |
|---|---|---|
| Quadratic | Brier | RPS |
| Logarithmic | Log score (cross-entropy) | Ranked log score |

It is strictly proper (a sum of strictly proper binary log scores, and F determines p), linear in
the target, and its excess over the minimum is Σ_k KL(Bern(G_k) ‖ Bern(F_k)), a threshold-by-
threshold version of our KL metric. Mass two levels from the observed answer is wrong on two
thresholds, not one. Like the log score it is unbounded, and it pairs naturally with a
cumulative-link head, which parameterizes F_k directly. The plain log score can't be order-aware:
it is the only strictly proper rule (for more than two outcomes) that depends on p_y alone, so any
distance-aware rule has to look at the rest of the distribution.

*Sources.* The name comes from forecast verification, where the log score is called the
ignorance score (IGN). Tödter and Ahrens (2012), "Generalization of the Ignorance Score:
Continuous Ranked Version and Its Decomposition", *Monthly Weather Review* 140, 2005–2017,
doi:10.1175/MWR-D-11-00266.1, say in their abstract that IGN "can also be generalized to a ranked
version (RIGN)", present that as recent prior work, and introduce a continuous ranked version
(CRIGN) in analogy to the CRPS. The prior work is most likely Ahrens and Walser (2008),
"Information-Based Skill Scores for Probabilistic Forecasts", *Monthly Weather Review* 136,
352–363, doi:10.1175/2007MWR1931.1, whose ranked mutual-information skill scores, like the RPSS,
"compare cumulative probabilities for multiple event thresholds" (abstract). Both are closed
access and the publisher blocks automated fetches, so **the equation above is the threshold-sum
form consistent with both abstracts, not checked against the papers' own equations** (which may
also use log base 2, as the ignorance score usually does; the base only rescales). Citations
checked against Crossref; abstracts from OpenAlex. Neither paper is in Zotero.

**Wasserstein (earth mover's) distance as a loss.** On ordered levels, W₁ = Σ_k |F_k − G_k| (times
the gap between levels). Against the exact target it is minimized at p = t, but it isn't linear in
the target, so with noisy shares (or sampled labels) its optimum is biased. RPS is the proper
squared version.

**Cross-entropy + KL to a teacher.** KL(q ‖ p) = −Σ_k q_k log p_k − H(q), so it has the same
gradient as soft cross-entropy against the teacher's probabilities q. It is used to keep a
fine-tuned model close to an earlier one on replay data; the optimum on those rows is the teacher,
errors included. Forward KL, as here, makes the student cover all of the teacher's mass.

## For the survey share head

- Train on cross-entropy against the shares, plus λ · RPS over the scale options of ordered items,
  with λ tuned on dev (start at 0 and 0.5). No label smoothing and no Clef ordinal term. The
  ranked log score is the alternative ordinal term: same properness, log scale instead of
  quadratic, so it weights tail errors more.
- The ranked log score can also serve as an evaluation metric: an order-aware, log-scale
  companion to the KL and Wasserstein columns in `results/scores/summary.csv`.
- RPS covers only the on-scale options; off-scale substantive options ("Neither", "Depends") and
  non-answers are covered by cross-entropy alone, through the head's gates.
- No published decision model uses RPS or any proper ordinal term, so this would be new, not a
  replication (`score-heads.md`).

## Proper scores added to the scoring stage (2026-12-06)

`scripts/score.py` now also reports, per cell, Brier (Σ_k (p_k − q_k)²), soft cross-entropy
(−Σ p log q, with the same `kl_eps` smoothing as KL, so it equals KL plus the observed shares'
entropy), and, for items on an ordered scale, RPS and RIGN (ranked ignorance). `src/subpopdm/
metrics.py` has them; `tests/test_metrics.py` checks them on hand-computed cases.

- RPS and RIGN are the mean over the K − 1 thresholds, not the sum written in the table above, so
  items with different K sit on a common scale. Levels are equally spaced (only their order is
  used), unlike WD. As with WD, off-scale options are dropped and the rest renormalized.
- RIGN clips the predicted cumulative share to [eps, 1 − eps] with `kl_eps`; the observed
  cumulative shares are soft targets.
- These are raw scores, with no noise floor subtracted. The exact noise correction for Brier is in
  `group_decomposition.py`; the equivalent for RPS and RIGN is not done.

Do the model rankings change? Not much. On the cells every model shares (2,763 protocol A cells
for eight models; 627 GSS target cells for nine), the model order under Brier, cross-entropy, RPS,
RIGN and WD is the same as under KL except for swaps within noise. The one that matters for the
transfer runs: Brier and RPS put the zero-shot prompt with one context item ahead of the one with
eight (Brier 0.0226 against 0.0258), while TVD, KL, WD and cross-entropy put eight ahead
(KL 0.0405 against 0.0413). The two are within noise of each other either way. So the conclusions
in `transfer.md` don't depend on the choice of metric.
