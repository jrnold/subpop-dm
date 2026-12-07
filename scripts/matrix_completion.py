"""Stage `matrix_completion`: LLM-free predictions of group differences on the GSS target items
(JRN-599). See `subpopdm.transfer` for the method.

Reads `gss_transfer_split.yaml` (context and target items, fixed before any run) and the observed
GSS test cells in SubPOP's 22 groups. For each target item and group it predicts the group's
shares from the topline and the group's departures on the context items, with that group's
target cells hidden. Writes one prediction file per model to
data/processed/predictions/matcomp/<model>__none.parquet, only for target items:

- `matcomp_ridge_anchor_*`: ridge on the departures on the item's same-topic context items.
- `matcomp_ridge_all_*`: ridge on the departures on every context item.
- `matcomp_lowrank_*`: rank-r completion of the groups x items matrix (rank and penalty chosen
  on pseudo-targets among the context items; the choice is printed).

The suffix is the hold-out: `_attr` hides every group of the predicted group's attribute on the
target items (the fair comparison with the LLMs); `_group` hides only the group itself, which
leaks through the topline (see `subpopdm.transfer`) and is kept as an oracle.

The models train on other groups' target cells, so they are not new-question predictors; the
train_set is "none" only so that the scoring stages pick them up.
"""

import numpy as np
import pandas as pd
import yaml

from subpopdm import cells, paths, transfer
from subpopdm.groups import OVERALL

SPLIT = paths.ROOT / "gss_transfer_split.yaml"
OUTDIR = paths.PROCESSED / "predictions" / "matcomp"
SEED = 20261206


def main() -> None:
    split = yaml.safe_load(SPLIT.read_text())
    targets = sorted(split["targets"])
    context = sorted(split["context"])
    items = context + targets

    obs = cells.load()
    obs = obs[(obs["survey"] == "GSS") & (obs["protocol_a"] == "test")]
    top = obs[obs["group_id"] == OVERALL].set_index("qkey")
    grp = obs[(obs["group_id"] != OVERALL) & obs["in_subpop22"] & obs["usable"]]
    groups = sorted(grp["group_id"].unique())
    gi = {g: i for i, g in enumerate(groups)}

    k = {q: int(top.loc[q, "K"]) for q in items}
    start = {}
    pos = 0
    for q in items:
        start[q] = pos
        pos += k[q]
    d = np.zeros((len(groups), pos))
    mask = np.zeros((len(groups), pos), dtype=bool)
    for r in grp[grp["qkey"].isin(items)].itertuples():
        q, i = r.qkey, gi[r.group_id]
        sl = slice(start[q], start[q] + k[q])
        d[i, sl] = transfer.departure(r.p, top.loc[q, "p"])
        mask[i, sl] = True

    def cols(qs):
        return np.concatenate([np.arange(start[q], start[q] + k[q]) for q in qs])

    tgt_cols = cols(targets)
    has = {q: mask[:, start[q]] for q in items}  # a cell is usable for all of an item's slots

    attr = np.array([g.split("=")[0] for g in groups])
    blocks_attr = [np.flatnonzero(attr == a) for a in sorted(set(attr))]
    blocks_group = [np.array([i]) for i in range(len(groups))]

    preds: dict[str, dict] = {}
    for holdout, blocks in (("attr", blocks_attr), ("group", blocks_group)):
        same = {i: rows for rows in blocks for i in rows}
        for name, anchored in (
            (f"matcomp_ridge_anchor_{holdout}", True),
            (f"matcomp_ridge_all_{holdout}", False),
        ):
            preds[name] = {}
            for t in targets:
                sl = slice(start[t], start[t] + k[t])
                c = cols(split["targets"][t]["anchors"] if anchored else context)
                for g in groups:
                    i = gi[g]
                    if not has[t][i]:
                        continue
                    train = has[t].copy()
                    train[same[i]] = False
                    preds[name][(t, g)] = transfer.ridge_predict(
                        d[train][:, c], d[train][:, sl], d[i, c]
                    )

        # Choose rank and penalty without any target cell: drop the target columns for the
        # selection fits, and hide each block's pseudo-target context columns in turn.
        rng = np.random.default_rng(SEED)
        pseudo = sorted(rng.choice(context, size=len(context) // 3, replace=False).tolist())
        mask_sel = mask.copy()
        mask_sel[:, tgt_cols] = False
        rank, lam, errs = transfer.choose_lowrank(d, mask_sel, cols(pseudo), blocks=blocks)
        print(f"low-rank ({holdout}): rank {rank}, lambda {lam}")
        print("   errors", {k_: round(v, 2) for k_, v in sorted(errs.items())})
        recon = transfer.lowrank_loo(d, mask, tgt_cols, rank, lam, blocks)
        name = f"matcomp_lowrank_{holdout}"
        preds[name] = {}
        for t in targets:
            sl = slice(start[t], start[t] + k[t])
            for g in groups:
                i = gi[g]
                if has[t][i]:
                    preds[name][(t, g)] = recon[i, sl]

    OUTDIR.mkdir(parents=True, exist_ok=True)
    wave = int(obs["wave"].iloc[0])
    for name, p in preds.items():
        rows = []
        for (t, g), raw in p.items():
            dev = raw - raw.mean()
            rows.append(
                {
                    "survey": "GSS",
                    "wave": wave,
                    "qkey": t,
                    "group_id": g,
                    "pred": transfer.add_back(top.loc[t, "p"], dev),
                    "pred_nonsub": float(top.loc[t, "nonsub"]),
                    "model": name,
                    "train_set": "none",
                }
            )
        out = pd.DataFrame(rows)
        out.to_parquet(OUTDIR / f"{name}__none.parquet", compression="zstd", index=False)
        print(f"{name}: {len(out)} cells, {out['qkey'].nunique()} items")


if __name__ == "__main__":
    main()
