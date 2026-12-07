"""Stage `decisionformer`: write Protocol A cells as DecisionFormer training records.

One record per (group, question) cell: the group description is the ``state``, the question is
one ``choice`` question whose criteria are its substantive options in questionnaire order, and
the observed substantive shares are the soft ``targets``. ``family`` is the item's split
component, so DecisionFormer's leakage checks and bootstrap keep repeats together.

Files, in data/processed/decisionformer/protocol_a/:

- ``train.jsonl.gz``: SubPOP-Train items outside the validation stem split, SubPOP's 22 groups,
  n_eff of at least ``rung2.min_n_eff`` (the rung 2 set A training cells).
- ``dev.jsonl.gz`` and ``calibration.jsonl.gz``: the validation stem split's cells, divided by
  component, half each. Dev picks the checkpoint; calibration fits the temperature.
- ``predict.jsonl.gz``: requests (no targets) for every SubPOP-Eval (GSS) cell, to be scored
  locally. Test shares are never written here.

With ``--topline`` (stage `decisionformer_topline`), the bundle goes to ``protocol_a_topline/``
instead: each question's instructions end with the item's observed Overall shares (the topline,
the information the topline baseline gets), and Overall cells are left out, since their answer
would be in the prompt. Cells whose item has no Overall share are dropped.

These files hold Pew shares: they may go to private storage only (docs/notes/pew-license.md).
"""

import argparse
import gzip
import hashlib
import json
import sys

import duckdb
import numpy as np
import yaml

from subpopdm import cells, features, paths
from subpopdm.groups import OVERALL

QUESTION = "answer"


def _half(component: str) -> str:
    h = int(hashlib.sha256(component.encode()).hexdigest(), 16)
    return "dev" if h % 2 == 0 else "calibration"


def _labels(row) -> list[str]:
    return [
        lab
        for lab, k in zip(row.option_labels, row.option_kinds, strict=True)
        if k == "substantive"
    ]


def topline_text(labels: list[str], p: np.ndarray) -> str:
    """The item's Overall substantive shares as a sentence for the prompt."""
    shares = ", ".join(f"{lab} {100 * x:.1f}%" for lab, x in zip(labels, p / p.sum(), strict=True))
    return f"Answers from all respondents to this survey: {shares}."


def _record(row, with_targets: bool, topline: bool) -> dict:
    labels = _labels(row)
    if len(set(labels)) != len(labels):
        raise ValueError(f"{row.survey}:{row.wave}:{row.qkey}: duplicate option labels {labels}")
    rec = {
        "id": f"{row.survey}:{row.wave}:{row.qkey}|{row.group_id}",
        "family": row.component,
        "state": features.group_text(row.group_id),
        "questions": {
            QUESTION: {
                "type": "choice",
                "instructions": str(row.text_clean)
                + (
                    f"\n\n{topline_text(labels, np.asarray(row.p_top, dtype=float))}"
                    if topline
                    else ""
                ),
                "criteria": dict.fromkeys(labels),
            }
        },
    }
    if with_targets:
        p = np.asarray(row.p, dtype=float)
        p = p / p.sum()
        rec["targets"] = {QUESTION: dict(zip(labels, map(float, p), strict=True))}
    return rec


def _write(out, name: str, rows, with_targets: bool, topline: bool) -> int:
    n = 0
    with gzip.open(out / f"{name}.jsonl.gz", "wt", encoding="utf-8") as f:
        for row in rows.itertuples():
            rec = _record(row, with_targets, topline)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    return n


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topline", action="store_true")
    topline = parser.parse_args().topline
    out = paths.PROCESSED / "decisionformer" / ("protocol_a_topline" if topline else "protocol_a")
    min_n_eff = yaml.safe_load((paths.ROOT / "params.yaml").read_text())["rung2"]["min_n_eff"]
    df = cells.load()
    extra = duckdb.sql(
        f"""select survey, wave, qkey, i.text_clean, s.component
        from '{paths.PROCESSED / "items.parquet"}' i
        join '{paths.PROCESSED / "item_splits.parquet"}' s using (survey, wave, qkey)"""
    ).df()
    df = df.merge(extra, on=["survey", "wave", "qkey"], how="left", validate="many_to_one")
    if topline:
        top = df.loc[df["group_id"] == OVERALL, ["survey", "wave", "qkey", "p"]]
        top = top.rename(columns={"p": "p_top"})
        df = df.merge(top, on=["survey", "wave", "qkey"], how="inner", validate="many_to_one")
        df = df[df["group_id"] != OVERALL].reset_index(drop=True)
    in_a = (df["protocol_a"] == "train") & df["in_subpop22"] & (df["n_eff"] >= min_n_eff)
    val = in_a & (df["stem_split"] == "val")
    half = df["component"].map(_half)
    sets = {
        "train": (df[in_a & ~val], True),
        "dev": (df[val & (half == "dev")], True),
        "calibration": (df[val & (half == "calibration")], True),
        "predict": (df[df["protocol_a"] == "test"], False),
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, (subset, with_targets) in sets.items():
        rows = subset.sort_values(["survey", "wave", "qkey", "group_id"])
        n = _write(out, name, rows, with_targets, topline)
        print(f"{name}: {n} records, {rows['qkey'].nunique()} items", file=sys.stderr)


if __name__ == "__main__":
    main()
