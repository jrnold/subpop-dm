"""Train, validation and test splits for the four out-of-sample cases (protocol B), plus
SubPOP's own split (protocol A).

Protocol B has one training set: ATP waves up to ``train_max_wave``, question families in the
train stem split, and train-role groups. Every case is scored against that one model:

- same wave, new questions: test-split families in waves up to ``train_max_wave``, train groups;
- same wave, new groups: train-split families in those waves, held-out groups;
- new wave: waves from ``test_min_wave`` on, train groups, novel and repeated items separately;
- new survey: GSS 2022, groups that exist there.

Question families are split as a whole: grid siblings share a stem, split-form variants share a
family, and two more kinds of repeat are merged into one component, so a repeated item never sits
on both sides of the same-wave split and counts as repeated in the new-wave test:

- identical normalized text and substantive options (refusal labels vary across waves, so they
  are ignored);
- near-duplicates listed in near_duplicates.yaml: candidate pairs by embedding similarity with
  similar options, judged the same question by Claude Haiku agents and reviewed.
"""

import hashlib
import re
from typing import Any

import numpy as np
import pandas as pd
import yaml

from subpopdm import options, paths
from subpopdm.groups import OVERALL

TRAIN, VAL, TEST = "train", "val", "test"
_NORM = re.compile(r"[^a-z0-9]+")


def _unit_hash(seed: int, key: str) -> float:
    h = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def text_key(text: str, labels: list[str], kinds: list[str]) -> str:
    """Normalized text and substantive option labels; refusal and DK labels are ignored."""
    norm = _NORM.sub(" ", (text or "").lower()).strip()
    opts = "|".join(
        _NORM.sub(" ", lab.lower()).strip()
        for lab, k in zip(labels, kinds, strict=True)
        if k == options.SUBSTANTIVE
    )
    return f"{norm}#{opts}"


def near_duplicate_pairs() -> list[tuple[str, str]]:
    """Pairs of ``survey:wave:qkey`` ids judged the same question."""
    if not paths.NEAR_DUPLICATES.exists():
        return []
    entries = yaml.safe_load(paths.NEAR_DUPLICATES.read_text()) or []
    return [(e["a"], e["b"]) for e in entries if e["verdict"] == "same"]


def components(items: pd.DataFrame, pairs: list[tuple[str, str]] | None = None) -> pd.Series:
    """Union family keys that share a normalized text-and-options key, and the families of each
    near-duplicate pair. Returns a component id."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    fam = items["survey"] + ":" + items["family_key"]
    tkey = items.apply(
        lambda r: text_key(r["text_clean"], list(r["option_labels"]), list(r["option_kinds"])),
        axis=1,
    )

    def union(x: str, y: str) -> None:
        a, b = find(x), find(y)
        if a != b:
            parent[max(a, b)] = min(a, b)

    for f, t in zip(fam, "T:" + tkey, strict=True):
        union(f, t)
    ids = items["survey"] + ":" + items["wave"].astype(str) + ":" + items["qkey"]
    fam_of = dict(zip(ids, fam, strict=True))
    for a, b in pairs or []:
        if a in fam_of and b in fam_of:
            union(fam_of[a], fam_of[b])
    return fam.map(find)


def assign_stem_split(comp: pd.Series, fractions: list[float], seed: int) -> pd.Series:
    cut_train, cut_val = fractions[0], fractions[0] + fractions[1]
    u = comp.map(lambda c: _unit_hash(seed, c))
    return pd.Series(np.select([u < cut_train, u < cut_val], [TRAIN, VAL], TEST), index=comp.index)


def time_split(survey: str, wave: int, prm: dict[str, Any]) -> str | None:
    if survey == "GSS":
        return "new_survey"
    if wave <= prm["train_max_wave"]:
        return TRAIN
    if wave in prm["val_waves"]:
        return VAL
    if wave >= prm["test_min_wave"]:
        return TEST
    return None


def item_splits(
    items: pd.DataFrame, prm: dict[str, Any], pairs: list[tuple[str, str]] | None = None
) -> pd.DataFrame:
    """Split assignments. ``pairs`` are near-duplicates (default: near_duplicates.yaml)."""
    df = items.loc[items["keep"]].copy()
    df["component"] = components(df, near_duplicate_pairs() if pairs is None else pairs)
    df["stem_split"] = assign_stem_split(df["component"], prm["stem_fractions"], prm["seed"])
    df["time_split"] = [
        time_split(s, w, prm) for s, w in zip(df["survey"], df["wave"], strict=True)
    ]
    train_waves = (df["survey"] == "ATP") & (df["wave"] <= prm["train_max_wave"])
    seen = set(df.loc[train_waves, "component"])
    seen_train = set(df.loc[train_waves & (df["stem_split"] == TRAIN), "component"])
    df["repeat_of_train_wave"] = df["component"].isin(seen) & ~train_waves
    df["repeat_of_train_item"] = df["component"].isin(seen_train) & ~train_waves
    df["protocol_a"] = np.select(
        [df["in_subpop_train"], df["survey"] == "GSS"], [TRAIN, TEST], default=None
    )
    df["protocol_b_train"] = train_waves & (df["stem_split"] == TRAIN)
    return df[
        [
            "survey",
            "wave",
            "qkey",
            "family_key",
            "component",
            "stem_split",
            "time_split",
            "repeat_of_train_wave",
            "repeat_of_train_item",
            "protocol_a",
            "protocol_b_train",
        ]
    ]


def group_splits(groups: pd.DataFrame, prm: dict[str, Any]) -> pd.DataFrame:
    attr_role = {a: r for r, attrs in prm["heldout_attributes"].items() for a in attrs}
    level_role = {
        f"{a}={lvl}": r
        for r, by_attr in prm["heldout_levels"].items()
        for a, lvls in by_attr.items()
        for lvl in lvls
    }

    def single(gid: str) -> tuple[str, str]:
        attr = gid.split("=", 1)[0]
        if attr in attr_role:
            return attr_role[attr], "heldout_attribute"
        if gid in level_role:
            return level_role[gid], "heldout_level"
        return TRAIN, "seen"

    roles, kinds = [], []
    for gid in groups["group_id"]:
        if gid == OVERALL:
            roles.append(TRAIN)
            kinds.append("seen")
            continue
        parts = [single(p) for p in gid.split("&")]
        if len(parts) == 1:
            roles.append(parts[0][0])
            kinds.append(parts[0][1])
            continue
        # An intersection is never trained on. It goes to the test role unless one of its parts
        # is a validation group.
        roles.append(VAL if any(r == VAL for r, _ in parts) else TEST)
        kinds.append("intersection")
    out = groups.copy()
    out["group_role"] = roles
    out["group_kind"] = kinds
    return out


def complement_leaks(group_roles: pd.DataFrame) -> pd.DataFrame:
    """Held-out single-attribute groups pinned down by Overall plus the training levels.

    If Overall and every other level of an attribute are in training, one held-out level's
    shares follow from them. With two or more levels held out, only their sum is pinned down.
    """
    single = group_roles[group_roles["n_attributes"] == 1].copy()
    single["attribute"] = single["attributes"].str[0]
    rows = []
    for attr, g in single.groupby("attribute"):
        held = g[g["group_role"] != TRAIN]
        if 0 < len(held) <= len(g) and (g["group_role"] == TRAIN).any():
            rows.append(
                {
                    "attribute": attr,
                    "n_levels": len(g),
                    "n_heldout": len(held),
                    "heldout_levels": "; ".join(held["group_id"]),
                    "single_level_determined": len(held) == 1,
                    "sum_determined": len(held) >= 1,
                }
            )
    return pd.DataFrame(rows)
