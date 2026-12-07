# Rung 3 plan: fine-tuned encoders and DecisionFormer

Written 2026-11-29 (Linear JRN-555). Nothing here has been run yet. It updates the rung 3
sections of `docs/training-approaches.md` and `docs/subpop-v2-proposal.md` with what rungs 1 and 2
found.

> **Decisions, 2026-11-29.**
>
> - Fine-tune the question encoder inside the rung 2 head first ("late fusion"), then train an
>   actual DecisionFormer model. DecisionFormer is the core of the project and runs whatever the
>   earlier rungs show: "larger decision models do worse than simpler ones" is a finding.
> - Remote training runs on Colab Pro (the user's account), not Kaggle.
> - Protocol A only for now: train on SubPOP-Train, test on SubPOP-Eval (GSS).
> - Use the newest Qwen. As of 2026-11-29 that is Qwen3.8 (2026-08), whose only open dense model
>   is `Qwen/Qwen3.8-27B`. The newest small dense models are Qwen3.5 (0.8B, 2B, 4B, 9B; 2026-03).
>   Qwen 4 has no open weights yet. Checked against the Qwen organization's model list on Hugging
>   Face.

## Plan

| Step | Model | Where | Purpose |
|---|---|---|---|
| 0 | Rung 2 text head, 3 seeds | Laptop | Noise band: KL moved 0.157 to 0.170 between runs |
| 1 | ModernBERT-base fine-tuned inside the rung 2 head | Laptop | Are frozen embeddings the bottleneck? |
| 2 | DecisionFormer, ModernBERT-base, `option_scoring` head | Laptop | First DecisionFormer model; same backbone as step 1 |
| 3 | DecisionFormer, Qwen3.5-0.8B and 4B, LoRA | Laptop (0.8B), Colab L4 (4B) | Does backbone size help? |
| 4 | DecisionFormer, Qwen3.8-27B, QLoRA | Colab A100 | Newest Qwen, the top of the ladder |

Every step runs; none is gated on the one before. Each is compared with the rung 1 and 2 models
and with each other, against the step 0 noise band. Steps 1 and 2 share a backbone, so their
difference is late against early fusion (below), with nothing else changed.

Supporting work, all local:

- **Read DecisionFormer's source** before writing code, since `training-approaches.md` is based on
  the blog post only: soft targets, `option_scoring`, the plugin API for the share head, sample
  weights, MPS support, and whether it loads Qwen3.8's text model (it is published as an
  image-text-to-text model).
- **Add OpinionQA as a Protocol A test case.** SubPOP-Eval is only 132 GSS questions, so its
  scores are noisy (rung 2's GSS KL swung from 0.302 to 0.244 between runs). OpinionQA is SubPOP's
  other test set; its distributions are in the repo's `opinionqa.csv` (`data-pipeline.md`) but no
  scoring case uses them yet.

## What rung 2 changed

- **Text is the weak link.** The text-only head ties the option-set mean on new questions (KL
  0.170 against 0.169) and is no better than uniform on GSS (0.244 to 0.279 against 0.245). The
  topline head works (new-question KL 0.031 to 0.017), so the group part of the model is fine.
- **Options are unordered.** The ordinal location and shape terms in the proposal's share head are
  dropped; the head sees no option positions (`test_options_are_unordered`). WD on ordered items is
  scored, not trained on.
- **Rung 2 ran locally on MPS.** The pipeline, splits and scoring are DVC stages that already
  accept new prediction files.

## Size of the problem

Protocol A trains on 2,934 SubPOP-Train items (validation from their validation stem split) and
tests on 132 GSS items. With SubPOP's 22 groups that is about 60,000 training cells. How the
question reaches the encoder decides the cost:

| Design | Encoder passes per epoch | Tokens per epoch (about) |
|---|---|---|
| Late fusion (step 1): encode each item and its option labels once; the head combines them with the group embedding, as in rung 2 | 2,934 items | 0.4M |
| Early fusion (steps 2 to 4): the group is in the prompt, one prompt per cell (SubPOP, DecisionFormer) | about 60,000 cells | 7M |

These assume about 120 tokens per prompt. They are estimates to check with a one-batch timing run.

- **ModernBERT-base (150M):** minutes per epoch late, under an hour early, on the M3.
- **Qwen3.5-0.8B, LoRA, bf16:** fits in 16 GB. bitsandbytes 4-bit doesn't run on MPS, so a local
  run is 16-bit. Time one batch; move to Colab if an epoch takes more than a few hours.
- **Qwen3.5-4B:** too large to train on 16 GB. Colab L4 in 4-bit.
- **Qwen3.8-27B:** about 15 GB of weights in 4-bit, so an A100 (40 or 80 GB). At very roughly
  1,000 tokens a second, an epoch is about 2 hours.

## Step 1 design (late fusion)

- **Code:** extend `rung2.py` with a trainable encoder. The head, loss, early stopping and the
  `scores` stage stay as they are, so any change comes from the encoder. Text and topline
  variants.
- **Encoder input:** the cleaned question text, as in rung 2. The option labels go through the
  same fine-tuned encoder separately, one per label, so option order still can't matter. Putting
  them in the question string would make the embedding depend on list order.
- **Groups:** the frozen group-description embeddings from rung 2.
- **Training:** a lower learning rate for the encoder than for the head (about 2e-5 against 1e-3),
  early stopping on validation KL, 3 seeds. Rung 2's validation KL was best within 3 epochs and
  then got worse; fine-tuning makes memorizing training questions easier, so watch that curve.

## Steps 2 to 4 design (DecisionFormer)

- **Prompt:** the group description, the question and its options. One record per (group,
  question) cell, with the observed substantive shares as soft targets.
- **Head:** `option_scoring`, which scores each option from its own text and so doesn't depend on
  option order. Register the share head as a plugin only if DecisionFormer's head can't take soft
  targets over a variable number of options. Shuffle options during training either way.
- **Loss:** soft cross-entropy, unweighted, as in rung 2. DecisionFormer's sample weights are all
  1 (`training-approaches.md`), so that is the default anyway.
- **Calibration:** DecisionFormer fits one temperature per question type on a held-out file. Use
  the validation stem split for it, and report raw and calibrated scores.
- **Topline variant:** add the Overall shares to the prompt as text ("Overall: 45% favor, ..."),
  since early fusion has no residual input. Text-only first.

## Colab setup

What has to exist before the first Colab run. The user does the steps marked **(you)**; I can't
sign in or approve access.

1. **A training bundle in a private GCS path,** such as `gs://<your-bucket>/subpop-colab/`, written by
   a new local stage: the Protocol A training and validation cells, items, options and groups. Test
   shares stay off Colab; the notebook only writes predictions, and scoring stays local. The bundle
   holds Pew shares, so the path stays private (`pew-license.md`).
2. **The code as a wheel** of `subpopdm`, uploaded to the same path. The source repo is private, so
   Colab can't clone it without a GitHub token, and a wheel avoids putting one in the notebook.
3. **A short bootstrap notebook,** kept in the repo with outputs stripped and copied to your Drive.
   It authenticates, copies the bundle and wheel, installs DecisionFormer and its pinned
   dependencies (transformers 5.20 or later, PyTorch 2.6 or later), runs the training script, and
   writes the LoRA adapter, metrics and predictions back to GCS after every epoch. Colab disks are
   wiped when a session ends.
4. **(you) Sign in once per session:** `google.colab.auth.authenticate_user()` asks you to approve
   access with your Google account, which must be able to read and write the bucket.
5. **(you) Pick the runtime:** L4 for the 4B run, A100 for the 27B run. Colab Pro gives these
   subject to availability. Pro has no background execution, so keep the tab open until a run
   finishes, then disconnect: compute units are charged while a runtime is connected.
6. **Model downloads** from Hugging Face need no token for the Qwen models if they are ungated.
   Check Qwen3.8-27B's model card for gating before the run.
7. **Back to DVC:** a local stage pulls the prediction files from GCS into
   `data/processed/predictions/` and the `scores` stage scores them. How a remote run fits the data
   baseline (which wants outputs produced by stages) is open; `dvc import-url` is one option.

**Cost.** Steps 0 to 2 are free. On Colab Pro, an L4 uses about 1.7 compute units an hour and an
A100 about 5.4 (third-party figures; check them in Colab). The smoke test measured
8.16 compute units an hour for an A100 and 3.6 hours an epoch for the 27B model, so a 2-epoch
27B run with evaluation is about 60 compute units; the balance was about 590. Each Colab run goes through the
`paid-run` checklist, starting with a one-batch timing run.

## Privacy

- Shares, bootstrap replicates and per-cell predictions stay in the private bucket and on the
  laptop. The Colab notebook is never shared, and its outputs aren't saved into it.
- LoRA adapters and aggregate metrics may be published.
