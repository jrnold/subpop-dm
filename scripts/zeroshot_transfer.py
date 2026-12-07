"""Stage `zeroshot_transfer` (frozen): the group-level Set A/Set B protocol, zero-shot (JRN-600).

A group-level version of the cross-survey transfer design in Ku et al. 2026 (arXiv 2607.03091):
for a GSS target item, the prompt gives the group (SubPOP's steering pair), the item's topline
(the Overall shares), and the group's observed shares on k context items. The model is asked,
as in `zeroshot_openrouter.py --method verbalized`, for the percentage of the group choosing each
option. k = 0 is the topline-only control.

Targets and context come from `gss_transfer_split.yaml` (fixed before any run). For a target, the
context items are its same-topic anchors in a fixed random order, then the other context items
in a fixed random order (both seeded per target, the same for every group and every k, so a
smaller k is a prefix of a larger one); a group's prompt takes the first k of them on which the
group has a usable cell. Each record keeps the context items used and how many were same-topic.

The prompts hold GSS question text, topline shares and group shares only (public NORC data, no
Pew data). Needs OPENROUTER_API_KEY. Qwen3.8-27B pinned to one provider, as in the baseline.
`--dry-run` prints prompts without calling the API.
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import duckdb
import numpy as np
import yaml
import zeroshot_openrouter as zs

from subpopdm import cells, paths
from subpopdm.groups import OVERALL

SPLIT = paths.ROOT / "gss_transfer_split.yaml"
SEED = 20261206


def pct(p: np.ndarray) -> list[str]:
    return [f"{100 * x:.0f}%" for x in p]


def shares_block(question: str, labels: list[str], p: np.ndarray) -> str:
    lines = [f"Question: {question}"]
    for i, (lab, share) in enumerate(zip(labels, pct(p), strict=True)):
        lines.append(f"{zs.LETTERS[i]}. {lab}: {share}")
    return "\n".join(lines)


def build_prompt(
    group_id: str,
    question: str,
    labels: list[str],
    topline: np.ndarray,
    context_blocks: list[str],
    steer: dict,
) -> str:
    parts = [zs.context(group_id, steer)]
    if context_blocks:
        parts.append(
            "How U.S. adults like this one answered other questions in the General Social "
            "Survey (percent choosing each option, among those who gave an answer):\n\n"
            + "\n\n".join(context_blocks)
        )
    top = ", ".join(f"{zs.LETTERS[i]}. {s}" for i, s in enumerate(pct(topline)))
    parts.append(
        f"Among all U.S. adults, the percentages choosing each option of the question below "
        f"are: {top}."
    )
    options = "\n".join(f"{zs.LETTERS[i]}. {lab}" for i, lab in enumerate(labels))
    parts.append(
        "Consider the U.S. adults in the group described at the top (those who would answer "
        "the first question as shown). What percentage of them would choose each option of the "
        f"following question?\n\nQuestion: {question}\n{options}\n\n"
        "If the exact figures for this group are not given, give your best estimate from "
        "what is given above and what you know about public opinion. "
        "Respond with only a JSON object that maps each option letter to a percentage, with "
        "the percentages summing to 100."
    )
    return "\n\n".join(parts)


def context_order(split: dict) -> dict[str, list[tuple[str, bool]]]:
    """Per target: the context items to try, same-topic anchors first, each in a seeded order."""
    out = {}
    for t in sorted(split["targets"]):
        rng = np.random.default_rng([SEED, sum(map(ord, t))])
        anchors = list(split["targets"][t]["anchors"])
        others = [c for c in split["context"] if c not in anchors]
        a = [anchors[i] for i in rng.permutation(len(anchors))]
        o = [others[i] for i in rng.permutation(len(others))]
        out[t] = [(q, True) for q in a] + [(q, False) for q in o]
    return out


def requests_table(k: int) -> list[dict]:
    split = yaml.safe_load(SPLIT.read_text())
    order = context_order(split)
    steer = zs.steering()
    df = cells.load()
    df = df[(df["survey"] == "GSS") & (df["protocol_a"] == "test")]
    items = paths.PROCESSED / "items.parquet"
    text = duckdb.sql(f"select survey, wave, qkey, text_clean from '{items}'").df()
    df = df.merge(text, on=["survey", "wave", "qkey"], how="left", validate="many_to_one")
    df["labels"] = [
        [lab for lab, kind in zip(labs, kinds, strict=True) if kind == "substantive"]
        for labs, kinds in zip(df["option_labels"], df["option_kinds"], strict=True)
    ]
    info = df.drop_duplicates("qkey").set_index("qkey")[["text_clean", "labels"]]
    top = df[df["group_id"] == OVERALL].set_index("qkey")["p"]
    by_cell = {(r.qkey, r.group_id): r.p for r in df.itertuples() if r.usable}
    groups = df[df["in_subpop22"] & df["usable"] & (df["group_id"] != OVERALL)]
    out = []
    for row in (
        groups[groups["qkey"].isin(split["targets"])].sort_values(["qkey", "group_id"]).itertuples()
    ):
        used, blocks, same = [], [], 0
        for q, is_same in order[row.qkey]:
            if len(used) == k:
                break
            p = by_cell.get((q, row.group_id))
            if p is None:
                continue
            used.append(q)
            same += is_same
            blocks.append(shares_block(str(info.loc[q, "text_clean"]), info.loc[q, "labels"], p))
        labels = row.labels
        out.append(
            {
                "id": f"{row.survey}:{row.wave}:{row.qkey}|{row.group_id}",
                "labels": labels,
                "context_items": used,
                "n_same_topic": same,
                "verbalized": build_prompt(
                    row.group_id, str(row.text_clean), labels, top[row.qkey], blocks, steer
                ),
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, required=True, help="context items per prompt")
    parser.add_argument("--model", default="qwen/qwen3.8-27b")
    parser.add_argument("--limit", type=int, help="only the first N cells (a smoke test)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    reqs = requests_table(args.k)
    if args.dry_run:
        for r in (reqs[0], reqs[len(reqs) // 2]):
            print(r["id"], r["context_items"], r["n_same_topic"], "\n" + r["verbalized"], "\n---")
        print(f"{len(reqs)} requests")
        return
    key = os.environ["OPENROUTER_API_KEY"]
    name = args.model.replace("/", "__") + f"__transfer_k{args.k}.jsonl"
    out = paths.ROOT / "data/interim/zeroshot" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(line)["id"] for line in out.open()}
    todo = [r for r in reqs if r["id"] not in done][: args.limit]
    failures = 0
    with out.open("a") as f, ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(zs.call_verbalized, args.model, r, key): r for r in todo}
        for fut in as_completed(futures):
            r = futures[fut]
            try:
                rec = fut.result()
                rec |= {
                    "k": args.k,
                    "context_items": r["context_items"],
                    "n_same_topic": r["n_same_topic"],
                }
                f.write(json.dumps(rec) + "\n")
                f.flush()
            except Exception as error:  # logged; a rerun retries the cell
                failures += 1
                print(f"{r['id']}: {error}", file=sys.stderr)
    print(f"{len(todo) - failures} written, {failures} failed, {len(done)} already done")


if __name__ == "__main__":
    main()
