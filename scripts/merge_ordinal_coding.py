"""Merge agent-coded option lists into ordinal_sets.yaml, validating each entry.

Reads the batches from `export_option_lists.py` and the coded files beside them
(~/data/subpop/ordinal-coding/coded/). Entries already in ordinal_sets.yaml with
``reviewed: true`` are kept as they are, so hand review survives a re-merge.

Checks per entry: the key matches, positions has one value per label, ordered lists have at
least two non-null positions and positions are null throughout for unordered lists. Prints
problems and the ambiguous entries for review.
"""

import json
import sys
from pathlib import Path

import yaml

from subpopdm import paths

ROOT = Path.home() / "data" / "subpop" / "ordinal-coding"
OUT = paths.ROOT / "ordinal_sets.yaml"


def problems(src: dict, coded: dict) -> list[str]:
    out = []
    if coded.get("key") != src["key"]:
        out.append("key mismatch")
    pos = coded.get("positions")
    if not isinstance(pos, list) or len(pos) != len(src["labels"]):
        out.append("positions length")
        return out
    on_scale = [p for p in pos if p is not None]
    if coded.get("ordered"):
        if len(on_scale) < 2:
            out.append("ordered with fewer than two positions")
        if len(set(on_scale)) < len(on_scale):
            out.append("tied positions")
    elif on_scale:
        out.append("unordered with positions")
    return out


def main() -> None:
    existing = {}
    if OUT.exists():
        existing = {e["key"]: e for e in yaml.safe_load(OUT.read_text()) or []}
    merged, bad = [], []
    for batch in sorted((ROOT / "batches").glob("batch_*.json")):
        src = json.loads(batch.read_text())
        coded_path = ROOT / "coded" / batch.name
        coded = json.loads(coded_path.read_text()) if coded_path.exists() else []
        by_key = {c.get("key"): c for c in coded}
        for s in src:
            prev = existing.get(s["key"])
            if prev and prev.get("reviewed"):
                merged.append(prev)
                continue
            c = by_key.get(s["key"])
            issues = ["missing"] if c is None else problems(s, c)
            if issues:
                bad.append((batch.name, s["key"], issues))
                continue
            merged.append(
                {
                    "key": s["key"],
                    "labels": s["labels"],
                    "ordered": bool(c["ordered"]),
                    "positions": c["positions"],
                    "ambiguous": bool(c.get("ambiguous")),
                    "note": c.get("note") or "",
                    "reviewed": False,
                    "items": s["items"],
                    "surveys": s["surveys"],
                }
            )
    OUT.write_text(
        "# Ordinal coding of every substantive option list with 3+ options (key as in\n"
        "# options.option_key). Positions follow `labels`; null is off the scale. Coded by\n"
        "# Claude Haiku agents, ambiguous ones reviewed by hand (`reviewed: true`).\n"
        + yaml.safe_dump(merged, sort_keys=False, allow_unicode=True, width=100)
    )
    n_amb = sum(e["ambiguous"] and not e["reviewed"] for e in merged)
    print(
        f"{len(merged)} merged, {len(bad)} invalid, {n_amb} ambiguous unreviewed", file=sys.stderr
    )
    for name, key, issues in bad:
        print(f"  INVALID {name}: {key} -> {issues}", file=sys.stderr)


if __name__ == "__main__":
    main()
