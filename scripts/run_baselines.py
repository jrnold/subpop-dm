"""Stage `baselines`: reference predictions for every stored cell.

Writes one parquet per (baseline, training set) to data/processed/predictions/baselines/. Training
set B is protocol B's training items and groups; A is SubPOP-Train with SubPOP's 22 groups.
Baselines that fit nothing have training set "none".
"""

import yaml

from subpopdm import baselines, cells, io, paths

OUT = paths.PROCESSED / "predictions" / "baselines"


def main() -> None:
    prm = yaml.safe_load((paths.ROOT / "params.yaml").read_text())["baselines"]
    df = cells.load()
    enough = df["n_eff"] >= prm["min_n_eff_train"]
    train = {
        "B": df["protocol_b_train"] & (df["group_role"] == "train") & enough,
        "A": (df["protocol_a"] == "train") & df["in_subpop22"] & enough,
    }
    runs = {
        ("uniform", "none"): lambda: baselines.uniform(df),
        ("topline", "none"): lambda: baselines.topline(df),
        ("persistence", "none"): lambda: baselines.persistence(df),
    }
    for ts, mask in train.items():
        runs[("optionset_mean", ts)] = lambda m=mask: baselines.optionset_mean(df, m)
        runs[("optionset_group_mean", ts)] = lambda m=mask: baselines.optionset_group_mean(df, m)
        runs[("topline_shift", ts)] = lambda m=mask: baselines.topline_shift(
            df, m, prm["shift_eps"]
        )
    for (model, ts), run in runs.items():
        pred = run()
        pred["model"] = model
        pred["train_set"] = ts
        pred["pred"] = [p.tolist() for p in pred["pred"]]
        io.write_parquet(pred, OUT / f"{model}__{ts}.parquet", keys=baselines.KEY)
        print(f"{model:22s} {ts:5s} {len(pred):8,d} cells")


if __name__ == "__main__":
    main()
