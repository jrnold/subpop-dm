"""Stage `group_difference_breakdown`: the group-difference part of the GSS error by item topic
and by grouping variable (JRN-601).

Applies `group_decomposition.decompose` to slices of the protocol A GSS test cells. A slice is a
set of items (all; an a priori partisan-salience level; a domain; a topic, from
`gss_topics.yaml`) crossed with a set of groups (all 22; the party and ideology groups; the other
demographic groups; or one grouping variable). Within a slice the differences are between the
slice's groups, so a grouping variable with two levels (sex) measures that one contrast.

Models are the ones with a full set of test cells and a story to tell: the topline (index 0 by
construction), the topline-prompted 4B, the d3 and Qwen 27B fine-tunes, and the zero-shot 27B
asked for percentages. They are paired on the same cells.

Writes `results/scores/group_difference_breakdown.csv` (aggregates only): one row per slice,
model and metric, with `n_questions` and `n_groups` (the most groups on any question) so small
slices can be read as small. Intervals are 95% percentile intervals from resampling questions.
"""

import group_decomposition as gd
import pandas as pd
import yaml

from subpopdm import baselines, groups, paths

MODELS = [
    "topline",
    "rung3_qwen4b_topline",
    "rung3_d3",
    "rung3_qwen27b",
    "qwen27b_zeroshot_verbalized",
]
KEEP = [
    "diff_share",
    "diff_index",
    "diff_direction",
    "diff_magnitude",
    "diff_resolution",
    "diff_miscal",
]
OUT = paths.RESULTS / "scores" / "group_difference_breakdown.csv"
B = 1000
PARTY_IDEOLOGY = {"POLPARTY", "POLIDEOLOGY"}


def attribute(group_id: str) -> str:
    return group_id.split("=")[0]


def item_slices(topics: dict) -> dict[tuple[str, str], set[str]]:
    out: dict[tuple[str, str], set[str]] = {}
    for topic, info in topics.items():
        items = set(info["items"])
        out[("topic", topic)] = items
        for kind, key in (("domain", "domain"), ("partisan", "partisan")):
            out.setdefault((kind, info[key]), set()).update(items)
    out[("all", "all")] = {i for v in topics.values() for i in v["items"]}
    return out


def group_slices(group_ids: list[str]) -> dict[tuple[str, str], set[str]]:
    out: dict[tuple[str, str], set[str]] = {("all", "all"): set(group_ids)}
    for g in group_ids:
        a = attribute(g)
        out.setdefault(("attribute", a), set()).add(g)
        kind = "party_ideology" if a in PARTY_IDEOLOGY else "other_demographic"
        out.setdefault(("set", kind), set()).add(g)
    return out


def main() -> None:
    topics = yaml.safe_load((paths.ROOT / "gss_topics.yaml").read_text())
    df = gd.restrict(gd.load(), models=MODELS, paired=True)
    df = df[df["group_id"] != groups.OVERALL]
    group_ids = sorted(df["group_id"].unique())
    rows = []
    for (ik, il), items in item_slices(topics).items():
        for (gk, gl), gs in group_slices(group_ids).items():
            sl = gd.restrict(df, items=items, groups=gs)
            n_groups = sl.groupby(baselines.ITEM)["group_id"].nunique().rename("n_g")
            sl = sl.merge(n_groups.reset_index(), on=baselines.ITEM)
            sl = sl[sl["n_g"] >= 2]
            if sl.empty:
                continue
            res = gd.decompose(sl, n_boot=B)
            res = res[res["metric"].isin(KEEP)]
            res = res.assign(
                item_kind=ik,
                items=il,
                group_kind=gk,
                groups=gl,
                n_groups=int(sl["n_g"].max()),
            )
            rows.append(res)
    out = pd.concat(rows, ignore_index=True)
    cols = ["item_kind", "items", "group_kind", "groups", "model", "metric"]
    out = out[[*cols, "value", "lo", "hi", "n_questions", "n_groups"]]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"{out[['item_kind', 'items', 'group_kind', 'groups']].drop_duplicates().shape[0]} slices")


if __name__ == "__main__":
    main()
