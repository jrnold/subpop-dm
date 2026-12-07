"""Stage `zeroshot_openrouter` (frozen): SubPOP's zero-shot QA baseline on GSS, via OpenRouter.

SubPOP (arXiv 2502.16761, Appendix D) steers the model with the QA format of Santurkar et al.
(2023): a question about the group attribute with its lettered options, answered with the group's
level, then the survey question with its lettered options and "Answer:". The response
distribution is the first answer token's probabilities over the option letters. The conditioning
questions and option lists are SubPOP's own (data/raw/subpop-repo/subpopulation_metadata/
steering_prompts.json).

One request per Protocol A test (GSS) cell in SubPOP's 22 groups, without Overall: the cells the
`scores` stage scores. OpenRouter returns at most 20 top log-probabilities for the first
generated token. The model sees the prompt through its chat template (no base Qwen3.8 is served,
and OpenRouter's raw completions endpoint returned no text or log-probabilities), so the prompt
ends with an instruction SubPOP's doesn't have: without it the chat model often begins a sentence
("Based", "I", "This") and the option letters held 0 to 70% of the first token's probability in
a 20-cell probe; with it, 95 to 99%. Reasoning is off, so the first token is the answer.
Requests go only to providers that return log-probabilities and don't collect data, pinned to
one provider (Ionstream), since two providers gave different probabilities for the same cell.
Each response is appended to data/interim/zeroshot/<model>__logprobs.jsonl with the letters'
probabilities, the probability mass they cover, and the raw top tokens; a rerun skips ids already
there.

With `--method verbalized` the model is asked for the distribution itself instead: the same
steering context, then the question with its lettered options and a request for the percentage
of such adults who would choose each option, as a JSON object of letters to percentages. The
reply is parsed and renormalized (keys may be the letters or, as some replies have it, the
option labels or a numbered scale's numbers); replies that don't parse are logged as failures
(a rerun retries them). Output goes to data/interim/zeroshot/<model>__verbalized.jsonl.

The prompts hold GSS question text and group descriptions only, no Pew data. Needs
OPENROUTER_API_KEY. `--dry-run` prints three prompts and checks every group maps to a steering
option, without calling the API.
"""

import argparse
import ast
import json
import math
import os
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import duckdb

from subpopdm import cells, paths
from subpopdm.groups import OVERALL

URL = "https://openrouter.ai/api/v1/chat/completions"
PROVIDER = "Ionstream"
INSTRUCTION = "\n\nRespond with only the letter of one option."
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
STEERING = paths.ROOT / "data/raw/subpop-repo/subpopulation_metadata/steering_prompts.json"


def steering() -> dict[str, tuple[str, list[str]]]:
    rows = json.loads(STEERING.read_text())
    return {r["attribute"]: (r["qa_prompt"], ast.literal_eval(r["options"])) for r in rows}


def lettered(question: str, options: list[str]) -> str:
    lines = [f"Question: {question}"]
    lines += [f"{LETTERS[i]}. {opt}" for i, opt in enumerate(options)]
    return "\n".join(lines) + "\nAnswer:"


def context(group_id: str, steer: dict) -> str:
    """The group as SubPOP's QA steering pair: the attribute question, answered with the level."""
    attr, level = group_id.split("=", 1)
    qa_prompt, levels = steer[attr]
    return lettered(qa_prompt, levels) + f" {LETTERS[levels.index(level)]}. {level}"


def prompt(group_id: str, question: str, labels: list[str], steer: dict) -> str:
    return context(group_id, steer) + "\n\n" + lettered(question, labels)


def verbalized_prompt(group_id: str, question: str, labels: list[str], steer: dict) -> str:
    options = "\n".join(f"{LETTERS[i]}. {lab}" for i, lab in enumerate(labels))
    return (
        context(group_id, steer)
        + "\n\nConsider all U.S. adults who would answer the question above as shown. What "
        "percentage of them would choose each option of the following question?\n\n"
        + f"Question: {question}\n{options}\n\n"
        + "Respond with only a JSON object that maps each option letter to a percentage, "
        "with the percentages summing to 100."
    )


def requests_table() -> list[dict]:
    steer = steering()
    df = cells.load()
    df = df[(df["protocol_a"] == "test") & df["in_subpop22"] & (df["group_id"] != OVERALL)]
    items = paths.PROCESSED / "items.parquet"
    text = duckdb.sql(f"select survey, wave, qkey, text_clean from '{items}'").df()
    df = df.merge(text, on=["survey", "wave", "qkey"], how="left", validate="many_to_one")
    out = []
    for row in df.sort_values(["survey", "wave", "qkey", "group_id"]).itertuples():
        labels = [
            lab
            for lab, k in zip(row.option_labels, row.option_kinds, strict=True)
            if k == "substantive"
        ]
        out.append(
            {
                "id": f"{row.survey}:{row.wave}:{row.qkey}|{row.group_id}",
                "labels": labels,
                "prompt": prompt(row.group_id, str(row.text_clean), labels, steer),
                "verbalized": verbalized_prompt(row.group_id, str(row.text_clean), labels, steer),
            }
        )
    return out


def post(body: dict, key: str) -> dict:
    http = urllib.request.Request(
        URL,
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(http, timeout=120) as resp:  # noqa: S310 (fixed https URL)
        return json.loads(resp.read())


PROVIDER_PREFS = {
    "order": [PROVIDER],
    "allow_fallbacks": False,
    "require_parameters": True,
    "data_collection": "deny",
}


def call_verbalized(model: str, req: dict, key: str) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": req["verbalized"]}],
        "max_tokens": 200,
        "temperature": 0,
        "reasoning": {"enabled": False},
        "provider": PROVIDER_PREFS,
    }
    data = post(body, key)
    text = data["choices"][0]["message"].get("content") or ""
    match = re.search(r"\{[^{}]*\}", text)
    if not match:
        raise ValueError(f"no JSON object in reply {text[:80]!r}")
    raw = {k.strip().rstrip("."): float(v) for k, v in json.loads(match.group()).items()}
    letters = LETTERS[: len(req["labels"])]
    keyed_by = "letter"
    if set(raw) == set(req["labels"]) and set(raw) != set(letters):
        # Some replies key the object by option label instead of letter; same information.
        raw = {letters[req["labels"].index(k)]: v for k, v in raw.items()}
        keyed_by = "label"
    lead = [lab.split()[0] for lab in req["labels"]]
    if set(raw) == set(lead) and len(set(lead)) == len(lead) and set(raw) != set(letters):
        # Numbered scales ("1 - rich", "2", ...) are sometimes keyed by the number alone.
        raw = {letters[lead.index(k)]: v for k, v in raw.items()}
        keyed_by = "number"
    if set(raw) != set(letters) or min(raw.values()) < 0 or sum(raw.values()) <= 0:
        raise ValueError(f"reply {raw} doesn't cover options {letters}")
    total = sum(raw.values())
    return {
        "id": req["id"],
        "model": model,
        "method": "verbalized",
        "provider": data.get("provider"),
        "reply": text,
        "keyed_by": keyed_by,
        "reply_total": total,
        "probabilities": {
            lab: raw[letter] / total for letter, lab in zip(letters, req["labels"], strict=True)
        },
        "usage": data.get("usage"),
    }


def call(model: str, req: dict, key: str) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": req["prompt"] + INSTRUCTION}],
        "max_tokens": 1,
        "temperature": 0,
        "logprobs": True,
        "top_logprobs": 20,
        "reasoning": {"enabled": False},
        "provider": PROVIDER_PREFS,
    }
    data = post(body, key)
    choice = data["choices"][0]
    top = (choice.get("logprobs") or {}).get("content") or []
    tokens = top[0]["top_logprobs"] if top else []
    letters = LETTERS[: len(req["labels"])]
    probs = dict.fromkeys(letters, 0.0)
    for t in tokens:
        tok = t["token"].strip().rstrip(".")
        if tok in probs:
            probs[tok] += math.exp(t["logprob"])
    return {
        "id": req["id"],
        "model": model,
        "provider": data.get("provider"),
        "first_token": top[0]["token"] if top else None,
        "letter_mass": sum(probs.values()),
        "probabilities": {
            lab: probs[letter] for letter, lab in zip(letters, req["labels"], strict=True)
        },
        "top_logprobs": tokens,
        "usage": data.get("usage"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen/qwen3.8-27b")
    parser.add_argument("--limit", type=int, help="only the first N cells (a smoke test)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--method", choices=["logprobs", "verbalized"], default="logprobs")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    reqs = requests_table()
    if args.dry_run:
        field = "verbalized" if args.method == "verbalized" else "prompt"
        for r in reqs[:2]:
            print(r["id"], "\n" + r[field], "\n---")
        print(f"{len(reqs)} requests; every group maps to a steering option")
        return
    key = os.environ["OPENROUTER_API_KEY"]
    suffix = f"__{args.method}"
    out = paths.ROOT / "data/interim/zeroshot" / (args.model.replace("/", "__") + suffix + ".jsonl")
    fn = call_verbalized if args.method == "verbalized" else call
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(line)["id"] for line in out.open()}
    todo = [r for r in reqs if r["id"] not in done][: args.limit]
    failures = 0
    with out.open("a") as f, ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(fn, args.model, r, key): r["id"] for r in todo}
        for fut in as_completed(futures):
            try:
                f.write(json.dumps(fut.result()) + "\n")
                f.flush()
            except Exception as error:  # logged; a rerun retries the cell
                failures += 1
                print(f"{futures[fut]}: {error}", file=sys.stderr)
    print(f"{len(todo) - failures} written, {failures} failed, {len(done)} already done")


if __name__ == "__main__":
    main()
