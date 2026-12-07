"""Stage `rung2@<variant>-<train_set>`: train the share head on frozen embeddings and predict.

Variant ``text`` sees question, option and group text only; ``topline`` also sees the question's
Overall shares. Training set B is protocol B's training items and groups, validated on the
same-wave new-question and new-group validation cells. Training set A is SubPOP-Train with
SubPOP's 22 groups; its items in the validation stem split are held out for early stopping.

Writes predictions for every stored cell to data/processed/predictions/rung2/, the weights to
data/models/rung2/, and training curves and summary metrics with DVCLive to results/rung2/.
"""

import argparse

import duckdb
import numpy as np
import pandas as pd
import torch
import yaml
from dvclive import Live

from subpopdm import baselines, cells, io, paths, rung2
from subpopdm.groups import OVERALL

FEATURES = paths.PROCESSED / "features"


def masks(df: pd.DataFrame, train_set: str, min_n_eff: float) -> tuple[np.ndarray, dict]:
    """Training cells, and validation cells per validation case."""
    usable = df["n_eff"] >= min_n_eff
    if train_set == "B":
        train = df["protocol_b_train"] & (df["group_role"] == "train")
        val = {
            "new_questions": (df["survey"] == "ATP")
            & (df["time_split"] == "train")
            & (df["stem_split"] == "val")
            & (df["group_role"] == "train"),
            "new_groups": df["protocol_b_train"] & (df["group_role"] == "val"),
        }
    else:
        in_a = (df["protocol_a"] == "train") & df["in_subpop22"]
        train = in_a & (df["stem_split"] != "val")
        val = {"new_questions": in_a & (df["stem_split"] == "val")}
    return np.flatnonzero(train & usable), {k: np.flatnonzero(v & usable) for k, v in val.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["text", "topline"], required=True)
    ap.add_argument("--train-set", choices=["A", "B"], required=True)
    args = ap.parse_args()
    prm = yaml.safe_load((paths.ROOT / "params.yaml").read_text())["rung2"]
    name = f"{args.variant}__{args.train_set}"
    torch.manual_seed(prm["seed"])
    rng = np.random.default_rng(prm["seed"])
    device = prm["device"]

    df = cells.load()
    read = lambda f: duckdb.sql(f"select * from '{FEATURES / f}'").df()  # noqa: E731
    qi, oi, gi, Q, Op, G = rung2.embedding_tables(
        read("questions.parquet"), read("options.parquet"), read("groups.parquet")
    )
    t = rung2.build_tensors(df, qi, oi, gi, prm["topline_eps"])
    train_idx, val_idx = masks(df, args.train_set, prm["min_n_eff"])
    if args.variant == "topline":
        # Overall cells are the input here, not a target.
        not_overall = (df["group_id"] != OVERALL).to_numpy()
        train_idx = train_idx[not_overall[train_idx]]
        val_idx = {k: v[not_overall[v]] for k, v in val_idx.items()}

    model = rung2.ShareHead(
        Q, Op, G, prm["dim"], prm["hidden"], prm["dropout"], topline=args.variant == "topline"
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=prm["lr"], weight_decay=prm["weight_decay"])
    out_dir = paths.RESULTS / "rung2" / name
    # Cross-entropy minus the targets' entropy is the mean KL, which is easier to read.
    target = t.target.numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.where(target > 0, target * np.log(target), 0.0).sum(axis=1)
    h_train = float(ent[train_idx].mean())
    h_val = {k: float(ent[v].mean()) for k, v in val_idx.items()}
    best, best_state, bad, best_epoch = np.inf, None, 0, 0
    with Live(dir=str(out_dir), dvcyaml=False, save_dvc_exp=False) as live:
        live.log_params(
            {"variant": args.variant, "train_set": args.train_set, "train_cells": len(train_idx)}
            | {f"val_cells_{k}": len(v) for k, v in val_idx.items()}
        )
        for epoch in range(prm["max_epochs"]):
            model.train()
            total = 0.0
            for b in rung2.batches(train_idx, prm["batch_size"], rng):
                log_p, target, mask = rung2.run_batch(model, t, b, device)
                loss = rung2.soft_cross_entropy(log_p, target, mask)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss.detach()) * len(b)
            train_loss = total / len(train_idx)
            # Early stopping uses the equal-weight mean over validation cases, so the larger
            # new-group set (seen questions) doesn't reward memorizing questions.
            val_kl = {
                k: rung2.mean_loss(model, t, v, prm["eval_batch_size"], device) - h_val[k]
                for k, v in val_idx.items()
            }
            val_loss = float(np.mean(list(val_kl.values())))
            live.log_metric("train/kl", train_loss - h_train)
            for k, v in val_kl.items():
                live.log_metric(f"val/{k}_kl", v)
            live.log_metric("val/kl", val_loss)
            live.next_step()
            shown = " ".join(f"{k} {v:.4f}" for k, v in val_kl.items())
            print(f"{name} epoch {epoch:2d} train KL {train_loss - h_train:.4f} val KL {shown}")
            if val_loss < best - 1e-5:
                best, bad, best_epoch = val_loss, 0, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= prm["patience"]:
                    break
        live.summary = {
            "best_val_kl": round(best, 5),
            "best_epoch": best_epoch,
            "epochs": epoch + 1,
        }

    model.load_state_dict(best_state)
    model_path = paths.DATA / "models" / "rung2" / f"{name}.pt"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v for k, v in best_state.items() if k not in ("Q", "Op", "G")}, model_path)

    pred = df[baselines.KEY].copy()
    pred["pred"] = [p.tolist() for p in rung2.predict(model, t, prm["eval_batch_size"], device)]
    pred["pred_nonsub"] = np.nan
    if args.variant == "topline":
        top_ns = df.loc[df["group_id"] == OVERALL, [*baselines.ITEM, "nonsub"]]
        pred["pred_nonsub"] = (
            df[baselines.ITEM].merge(top_ns, on=baselines.ITEM, how="left")["nonsub"].to_numpy()
        )
    pred["model"] = f"rung2_{args.variant}"
    pred["train_set"] = args.train_set
    io.write_parquet(
        pred, paths.PROCESSED / "predictions" / "rung2" / f"{name}.parquet", keys=baselines.KEY
    )


if __name__ == "__main__":
    main()
