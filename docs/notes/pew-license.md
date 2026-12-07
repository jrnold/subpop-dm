# Pew ATP data: terms and the project's sharing rule

Written 2026-11-28. This note is the one place for the sharing rule. Other docs point here.

## The rule

Decided by Jeff on 2026-11-28:

| What | Public (git, public repo, published page, public Kaggle) | Private third-party storage (GCS, private Kaggle dataset or notebook, private W&B project) |
|---|---|---|
| `.sav` files and other microdata | No | Yes |
| Cell shares (`shares.parquet`), bootstrap replicates | No | Yes |
| Per-cell tables that hold observed shares, or per-cell errors against them | No | Yes |
| Model weights | Yes | Yes |
| Aggregate metrics (mean TVD or KL, excess over the floor, per case or group) | Yes | Yes |
| Code, qkey lists, cleaning rules, split and group definitions, counts | Yes | Yes |

"Private" means the owner alone has access, nothing public: no public link, no public Kaggle
dataset, no published artifact. Model weights can be released because they hold no microdata or
shares, even though they were trained on them.

Per-cell predictions on their own (no observed shares beside them) aren't covered by the rule.
Anyone with public weights can regenerate them, so they're no more sensitive than the weights. Keep
them private by default anyway, since per-cell result tables tend to get joined with the observed
shares.

## What Pew's terms say

Checked 2026-11-28 on pewresearch.org. Not legal advice.

- The download checkbox asks the user to agree to the general Terms of Use (effective 2018-05-25,
  `https://www.pewresearch.org/about/terms-and-conditions/`).
- Section 1 grants a personal, revocable, nonexclusive, nontransferable license to Pew content. It
  requires attribution in Pew's citation format (Section 2) and bars implying Pew's endorsement.
  It sets no purpose limit and says nothing about commercial use.
- Section 13, the survey-data section (non-transferable, non-sublicensable, excerpts only, "Pew
  bears no responsibility" disclaimer), excludes ATP. ATP data is "governed by their own terms and
  conditions". Section 14 (no attempts to re-identify respondents) is tied to Section 13's
  definition of the data, so whether it covers ATP is unclear.
- I couldn't find the separate ATP terms. They aren't on the ATP datasets page, a wave page, the
  "how to access" post, the ATP codebook PDF, or the readme files in the zips. They may appear only
  in the click-through dialog at download time.
- Earlier docs said the data is for "personal, non-commercial research use only". No Pew page I
  found says that, so that wording has been dropped.

Open: read and save the dialog text at the next download, and ask info@pewresearch.org (Pew's
contact for dataset questions) for the ATP terms. Whatever the terms say, never try to identify
respondents, and cite Pew in releases.
