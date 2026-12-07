"""Merge agent-judged near-duplicate pairs into near_duplicates.yaml.

Reads the candidate batches from `export_dup_candidates.py` and the judged files beside them
(~/data/subpop/near-dup/judged/). Each pair judged "same" or "unsure" is written with its
verdict; pairs already in near_duplicates.yaml with ``reviewed: true`` keep their verdict. The
`splits` stage unions the families of every pair whose verdict is ``same``.
"""

import json
import sys
from pathlib import Path

import yaml

from subpopdm import paths

ROOT = Path.home() / "data" / "subpop" / "near-dup"


def main() -> None:
    existing = {}
    if paths.NEAR_DUPLICATES.exists():
        for e in yaml.safe_load(paths.NEAR_DUPLICATES.read_text()) or []:
            existing[(e["a"], e["b"])] = e
    pairs: dict[tuple[str, str], dict] = {}
    problems = []
    for batch in sorted((ROOT / "batches").glob("batch_*.json")):
        src = {r["query"]["id"]: r for r in json.loads(batch.read_text())}
        judged_path = ROOT / "judged" / batch.name
        if not judged_path.exists():
            problems.append(f"{batch.name}: not judged")
            continue
        judged = json.loads(judged_path.read_text())
        if len(judged) != len(src):
            problems.append(f"{batch.name}: {len(judged)} judged of {len(src)}")
        for j in judged:
            r = src.get(j.get("query"))
            if r is None:
                problems.append(f"{batch.name}: unknown query {j.get('query')}")
                continue
            texts = {c["id"]: c for c in r["candidates"]}
            for verdict in ("same", "unsure"):
                for cid in j.get(verdict) or []:
                    if cid not in texts:
                        problems.append(
                            f"{batch.name}: {cid} not a candidate of {r['query']['id']}"
                        )
                        continue
                    a, b = sorted([r["query"]["id"], cid])
                    pairs[(a, b)] = {
                        "a": a,
                        "b": b,
                        "verdict": verdict,
                        "similarity": texts[cid]["similarity"],
                        "note": j.get("note") or "",
                        "reviewed": False,
                    }
    pairs |= {key: prev for key, prev in existing.items() if prev.get("reviewed")}
    out = sorted(pairs.values(), key=lambda e: (e["a"], e["b"]))
    paths.NEAR_DUPLICATES.write_text(
        "# Near-duplicate ATP questions across families (ids are survey:wave:qkey). Candidates\n"
        "# from embedding similarity >= 0.90 with similar options; judged by Claude Haiku agents,\n"
        "# 'unsure' pairs reviewed by hand. The splits stage merges the families of 'same' pairs.\n"
        + yaml.safe_dump(out, sort_keys=False, allow_unicode=True, width=100)
    )
    n_same = sum(e["verdict"] == "same" for e in out)
    n_unsure = sum(e["verdict"] == "unsure" and not e["reviewed"] for e in out)
    print(f"{n_same} same, {n_unsure} unsure unreviewed, {len(problems)} problems", file=sys.stderr)
    for p in problems:
        print("  " + p, file=sys.stderr)


if __name__ == "__main__":
    main()
