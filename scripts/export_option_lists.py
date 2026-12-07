"""Export every distinct substantive option list (3+ options) for hand or agent coding.

Writes batches of lists to ~/data/subpop/ordinal-coding/batches/ (outside the repo: example
question text only, no responses). Each list has its key (as in `options.option_key`), the
labels in coded order, how many kept items use it, and up to two example questions. The coded
result goes in ordinal_sets.yaml.
"""

import json
import sys
from pathlib import Path

import duckdb

from subpopdm import options, paths

OUT = Path.home() / "data" / "subpop" / "ordinal-coding" / "batches"
BATCH = 100


def main() -> None:
    items = duckdb.sql(
        f"""select survey, wave, qkey, text_clean, option_labels, option_kinds
        from '{paths.PROCESSED / "items.parquet"}' where keep"""
    ).df()
    lists: dict[str, dict] = {}
    for it in items.itertuples():
        sub = [
            lab
            for lab, k in zip(it.option_labels, it.option_kinds, strict=True)
            if k == "substantive"
        ]
        if len(sub) < 3:
            continue
        key = options.option_key(list(it.option_labels), list(it.option_kinds))
        entry = lists.setdefault(
            key, {"key": key, "labels": sub, "items": 0, "surveys": set(), "examples": []}
        )
        entry["items"] += 1
        entry["surveys"].add(it.survey)
        if len(entry["examples"]) < 2:
            entry["examples"].append(str(it.text_clean)[:300])
    rows = sorted(lists.values(), key=lambda e: -e["items"])
    for e in rows:
        e["surveys"] = sorted(e["surveys"])
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("batch_*.json"):
        old.unlink()
    for b in range(0, len(rows), BATCH):
        path = OUT / f"batch_{b // BATCH:02d}.json"
        path.write_text(json.dumps(rows[b : b + BATCH], indent=1, ensure_ascii=False))
    print(f"{len(rows)} lists in {-(-len(rows) // BATCH)} batches -> {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
