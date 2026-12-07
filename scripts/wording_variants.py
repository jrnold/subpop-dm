"""List Pew's split-form wording experiments among the kept items (JRN-557).

A wording experiment is a family of items (`family_key` differs from `stem_key`) asked of random
halves of one wave with different wording, `F1` and `F2` in the qkey. This pairs each `F1` item
with the `F2` item of the same grid row (`_a`, `_b`, ...) and the same options, prints what
differs in the text, and measures how far apart the two halves' overall answers are (total
variation distance of the substantive shares, with the noise floor of two independent samples).

Families whose variants have different options or a different number of rows are different
questions rather than rewordings; they are listed and left out of the pairs.

Writes `~/data/subpop/wording_variants.csv` (per pair, with Overall shares' distances: derived from
Pew microdata, so outside git) and prints an aggregate summary.
"""

import difflib
import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from subpopdm import paths
from subpopdm.groups import OVERALL

OUT = Path.home() / "data" / "subpop" / "wording_variants.csv"
VARIANT = re.compile(r"F(\d)(?=(_|$))")
GRID = re.compile(r"(_[a-z]{1,2})?_W\d+$")


def row_key(qkey: str) -> str:
    """The qkey with its form number and wave removed: the grid row."""
    m = GRID.search(qkey)
    return VARIANT.sub("F", qkey[: m.start()] if m else qkey) + (m.group(1) or "" if m else "")


def diff_words(a: str, b: str) -> str:
    wa, wb = a.split(), b.split()
    sm = difflib.SequenceMatcher(a=wa, b=wb, autojunk=False)
    parts = [
        f"[{' '.join(wa[i1:i2])}] -> [{' '.join(wb[j1:j2])}]"
        for op, i1, i2, j1, j2 in sm.get_opcodes()
        if op != "equal"
    ]
    return "; ".join(parts)


def main() -> None:
    items = duckdb.sql(
        f"""select i.wave, i.qkey, i.stem_key, i.family_key, i.stem_text, i.item_text,
        i.option_labels, i.option_kinds, s.shares_sub, s.n_eff, s.usable
        from '{paths.PROCESSED / "items.parquet"}' i
        join '{paths.PROCESSED / "shares.parquet"}' s using (survey, wave, qkey)
        where i.keep and i.survey = 'ATP' and i.family_key <> i.stem_key
        and s.group_id = '{OVERALL}'"""
    ).df()
    items["form"] = items["stem_key"].str.extract(r"F(\d)$")[0]
    items["row"] = items["qkey"].map(row_key)
    pairs, skipped = [], []
    for fam, g in items.groupby("family_key"):
        forms = sorted(g["form"].unique())
        a = g[g["form"] == forms[0]].set_index("row")
        b = g[g["form"] == forms[1]].set_index("row") if len(forms) > 1 else a.iloc[:0]
        same_rows = set(a.index) == set(b.index)
        same_opts = same_rows and all(
            list(a.loc[r, "option_labels"]) == list(b.loc[r, "option_labels"]) for r in a.index
        )
        if not same_opts:
            skipped.append((fam, len(g), "different rows" if not same_rows else "different options"))
            continue
        for r in a.index:
            pa, pb = np.asarray(a.loc[r, "shares_sub"], float), np.asarray(b.loc[r, "shares_sub"], float)
            na, nb = float(a.loc[r, "n_eff"]), float(b.loc[r, "n_eff"])
            tvd = 0.5 * np.abs(pa - pb).sum()
            # Expected TVD between two independent samples of one distribution, to first order.
            pm = (pa + pb) / 2
            floor = 0.5 * np.sqrt(2 / np.pi) * np.sqrt(pm * (1 - pm) * (1 / na + 1 / nb)).sum()
            pairs.append(
                {
                    "family": fam,
                    "wave": int(a.loc[r, "wave"]),
                    "row": r,
                    "qkey_f1": a.loc[r, "qkey"],
                    "qkey_f2": b.loc[r, "qkey"],
                    "n_substantive": len(pa),
                    "tvd": round(float(tvd), 4),
                    "noise_floor": round(float(floor), 4),
                    "excess_tvd": round(float(tvd - floor), 4),
                    "text_diff": diff_words(
                        f"{a.loc[r, 'stem_text']} {a.loc[r, 'item_text'] or ''}",
                        f"{b.loc[r, 'stem_text']} {b.loc[r, 'item_text'] or ''}",
                    ),
                }
            )
    out = pd.DataFrame(pairs)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"{items['qkey'].nunique()} kept variant items in {items['family_key'].nunique()} families")
    for fam, n, why in skipped:
        print(f"  not a rewording: {fam} ({n} items, {why})")
    print(f"{len(out)} matched pairs in {out['family'].nunique()} families -> {OUT}")
    print(out.groupby("family")[["tvd", "noise_floor", "excess_tvd"]].mean().round(3).to_string())
    print(out["text_diff"].groupby(out["family"]).first().to_string())


if __name__ == "__main__":
    main()
