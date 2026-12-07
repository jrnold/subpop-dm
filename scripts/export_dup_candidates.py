"""Export candidate near-duplicate question pairs for agent judgment.

A query is an ATP item that can leak: a new-wave item (time split val or test), or a training-
wave item outside the train stem split. Its candidates are training-wave items in a different
component (and, for training-wave queries, a different stem split) whose question embedding has
cosine similarity of at least ``MIN_SIM`` and whose option lists have the same length and are
similar (difflib ratio of at least ``MIN_OPT``). Up to ``TOP`` candidates per query, most similar
first.

Embedding similarity alone can't tell a reworded repeat from a sibling in the same battery
("confidence in Netanyahu" vs "in Modi"), or tell paired-statement items apart (their text is
the generic "Which statement comes closer to your view?"), so each pair is judged with its
options. Writes batches to ~/data/subpop/near-dup/batches/ (question wording only, no
responses). Judged batches go to ~/data/subpop/near-dup/judged/, and
`merge_near_duplicates.py` writes near_duplicates.yaml.
"""

import json
import sys
from difflib import SequenceMatcher
from pathlib import Path

import duckdb
import numpy as np

from subpopdm import options, paths

OUT = Path.home() / "data" / "subpop" / "near-dup" / "batches"
MIN_SIM, MIN_OPT, TOP, BATCH = 0.90, 0.6, 5, 80


def item_id(survey: str, wave: int, qkey: str) -> str:
    return f"{survey}:{wave}:{qkey}"


def main() -> None:
    p = paths.PROCESSED
    q = duckdb.sql(
        f"""select q.survey, q.wave, q.qkey, q.emb, s.component, s.time_split, s.stem_split,
               i.text_clean, i.option_labels, i.option_kinds
        from '{p / "features" / "questions.parquet"}' q
        join '{p / "item_splits.parquet"}' s using (survey, wave, qkey)
        join '{p / "items.parquet"}' i using (survey, wave, qkey)
        where q.survey = 'ATP'"""
    ).df()
    okey = [
        options.option_key(list(lab), list(k))
        for lab, k in zip(q["option_labels"], q["option_kinds"], strict=True)
    ]
    n_opt = [k.count("|") + 1 for k in okey]
    emb = np.vstack(q["emb"].to_numpy()).astype(np.float32)
    ts, ss, comp = q["time_split"].to_numpy(), q["stem_split"].to_numpy(), q["component"]
    train_wave = ts == "train"
    query = np.flatnonzero(np.isin(ts, ["val", "test"]) | (train_wave & (ss != "train")))
    pool = np.flatnonzero(train_wave)
    sim = emb[query] @ emb[pool].T

    def show(i: int) -> dict:
        sub = [
            lab
            for lab, k in zip(q["option_labels"][i], q["option_kinds"][i], strict=True)
            if k == options.SUBSTANTIVE
        ]
        return {
            "id": item_id(q["survey"][i], int(q["wave"][i]), q["qkey"][i]),
            "text": str(q["text_clean"][i]),
            "options": sub,
        }

    rows = []
    for r, i in enumerate(query):
        cands = []
        for j in np.argsort(-sim[r]):
            if sim[r, j] < MIN_SIM or len(cands) >= TOP:
                break
            c = pool[j]
            if comp[c] == comp[i] or (train_wave[i] and ss[c] == ss[i]):
                continue
            if n_opt[c] != n_opt[i] or SequenceMatcher(None, okey[c], okey[i]).ratio() < MIN_OPT:
                continue
            cands.append(show(c) | {"similarity": round(float(sim[r, j]), 3)})
        if cands:
            rows.append({"query": show(i), "candidates": cands})
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("batch_*.json"):
        old.unlink()
    for b in range(0, len(rows), BATCH):
        path = OUT / f"batch_{b // BATCH:02d}.json"
        path.write_text(json.dumps(rows[b : b + BATCH], indent=1, ensure_ascii=False))
    n_pairs = sum(len(r["candidates"]) for r in rows)
    print(f"{len(rows)} queries, {n_pairs} pairs -> {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
