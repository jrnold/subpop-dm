"""Stage `shares`: weighted response shares per (item, group), with bootstrap noise floors.

Writes:
    data/processed/shares.parquet       one row per (survey, wave, qkey, group_id)
    data/processed/groups.parquet       one row per group
    data/interim/bootstrap/{source}.parquet  replicate counts per respondent, for rebuilding
                                             any cell's replicate shares
"""

import json

import duckdb
import numpy as np
import pandas as pd
import pyreadstat
import yaml

from subpopdm import groups, io, items, paths, shares


def _rows_for_items(
    survey: str,
    wave: int,
    item_rows: pd.DataFrame,
    values_of: dict[str, np.ndarray],
    weights: np.ndarray,
    gids: list[str],
    G,
    boot: np.ndarray,
    prm: shares.ShareParams,
) -> list[dict]:
    out = []
    for it in item_rows.itertuples():
        codes = list(it.option_codes)
        idx = shares.option_index(values_of[it.qkey], codes)
        cells = shares.item_cells(idx, len(codes), weights, G, boot)
        out.extend(
            {"survey": survey, "wave": wave, "qkey": it.qkey, **row}
            for row in shares.cell_rows(
                cells,
                gids,
                list(it.option_kinds),
                list(it.ordinal_positions),
                bool(it.is_ordinal),
                prm,
            )
        )
    return out


def main() -> None:
    params = yaml.safe_load((paths.ROOT / "params.yaml").read_text())["shares"]
    prm = shares.ShareParams(
        seed=params["seed"],
        n_boot=params["n_boot"],
        min_n_store=params["min_n_store"],
        min_n_eff=params["min_n_eff"],
    )
    pairs = params["intersections"]
    item_table = duckdb.sql(f"select * from '{paths.PROCESSED / 'items.parquet'}' where keep").df()
    rows: list[dict] = []
    all_gids: dict[str, None] = {}
    paths.BOOTSTRAP.mkdir(parents=True, exist_ok=True)

    for wave_key, wave_items in item_table[item_table["survey"] == "ATP"].groupby("wave"):
        wave = int(wave_key)
        weight = f"WEIGHT_W{wave}"
        _, header = pyreadstat.read_sav(paths.atp_file(wave), metadataonly=True)
        demo = [c for a in groups.ATP_ATTRIBUTES for c in a.columns if c in header.column_names]
        # W157 has no respondent id; its replicate file uses the row number instead.
        id_col = ["QKEY"] if "QKEY" in header.column_names else []
        cols = [*id_col, weight, *demo, *wave_items["qkey"]]
        df, meta = pyreadstat.read_sav(paths.atp_file(wave), usecols=cols)
        masks = groups.add_intersections(groups.atp_masks(df, meta.variable_value_labels), pairs)
        gids, G = groups.membership(masks)
        all_gids.update(dict.fromkeys(gids))
        boot = shares.bootstrap_counts(len(df), prm.n_boot, prm.seed, wave)
        io.write_parquet(
            shares.boot_frame(df["QKEY"].to_numpy() if id_col else np.arange(len(df)), boot),
            paths.BOOTSTRAP / f"ATP_W{wave}.parquet",
        )
        values_of = {q: df[q].to_numpy(dtype=float) for q in wave_items["qkey"]}
        rows += _rows_for_items(
            "ATP", wave, wave_items, values_of, df[weight].to_numpy(dtype=float), gids, G, boot, prm
        )
        print(f"W{wave}: {len(wave_items)} items, {len(gids)} groups")

    gss_items = item_table[item_table["survey"] == "GSS"]
    refined = json.loads(paths.GSS_REFINED.read_text())
    cols = ["id", "wtssnrps", *groups.GSS_COLUMNS, *gss_items["qkey"]]
    df, meta = pyreadstat.read_dta(paths.GSS_FILE, usecols=cols, user_missing=True)
    masks = groups.add_intersections(groups.gss_masks(df), pairs)
    gids, G = groups.membership(masks)
    all_gids.update(dict.fromkeys(gids))
    boot = shares.bootstrap_counts(len(df), prm.n_boot, prm.seed, 2022_000)
    io.write_parquet(
        shares.boot_frame(df["id"].to_numpy(), boot), paths.BOOTSTRAP / "GSS_2022.parquet"
    )
    values_of = {}
    for q in gss_items["qkey"]:
        mapping = items.gss_code_map(
            q, refined[q]["option_list"], df[q], meta.variable_value_labels.get(q, {})
        )
        values_of[q] = np.array([mapping[v][0] if v in mapping else np.nan for v in df[q]])
    weights = pd.to_numeric(df["wtssnrps"], errors="coerce").to_numpy(dtype=float)
    rows += _rows_for_items("GSS", 2022, gss_items, values_of, weights, gids, G, boot, prm)
    print(f"GSS 2022: {len(gss_items)} items, {len(gids)} groups")

    out = pd.DataFrame(rows)
    io.write_parquet(
        out, paths.PROCESSED / "shares.parquet", keys=["survey", "wave", "qkey", "group_id"]
    )
    io.write_parquet(
        groups.group_table(list(all_gids)), paths.PROCESSED / "groups.parquet", keys=["group_id"]
    )
    print(f"{len(out)} cells, {int(out['usable'].sum())} with n_eff >= {prm.min_n_eff}")


if __name__ == "__main__":
    main()
