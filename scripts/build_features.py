"""Stage `features`: frozen-encoder embeddings of questions, answer labels and groups.

Writes data/processed/features/{questions,options,groups}.parquet, each with an ``emb`` column
(unit-length float32 lists). The encoder and its revision are pinned in params.yaml.
"""

import duckdb
import numpy as np
import pandas as pd
import yaml
from sentence_transformers import SentenceTransformer

from subpopdm import features, io, paths

OUT = paths.PROCESSED / "features"


def embed(model: SentenceTransformer, texts: list[str], prm: dict) -> list[list[float]]:
    emb = model.encode(
        [prm["prefix"] + t for t in texts],
        batch_size=prm["batch_size"],
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return [row.tolist() for row in emb.astype(np.float32)]


def main() -> None:
    prm = yaml.safe_load((paths.ROOT / "params.yaml").read_text())["features"]
    model = SentenceTransformer(prm["model"], revision=prm["revision"], device=prm["device"])
    items = duckdb.sql(
        f"select survey, wave, qkey, text_clean, option_labels, option_kinds "
        f"from '{paths.PROCESSED / 'items.parquet'}' where keep"
    ).df()
    groups = duckdb.sql(f"select group_id from '{paths.PROCESSED / 'groups.parquet'}'").df()

    questions = items[["survey", "wave", "qkey", "text_clean"]].copy()
    questions["emb"] = embed(model, list(questions["text_clean"]), prm)
    io.write_parquet(questions, OUT / "questions.parquet", keys=["survey", "wave", "qkey"])

    options = pd.DataFrame({"label": features.option_labels(items)})
    options["emb"] = embed(model, list(options["label"]), prm)
    io.write_parquet(options, OUT / "options.parquet", keys=["label"])

    groups["text"] = [features.group_text(g) for g in groups["group_id"]]
    groups["emb"] = embed(model, list(groups["text"]), prm)
    io.write_parquet(groups, OUT / "groups.parquet", keys=["group_id"])
    print(f"{len(questions)} questions, {len(options)} labels, {len(groups)} groups")


if __name__ == "__main__":
    main()
