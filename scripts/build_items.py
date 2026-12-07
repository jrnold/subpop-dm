"""Stage `items`: parse every ATP wave and the GSS 2022 SubPOP-Eval questions into one table.

Writes data/processed/items.parquet, one row per (survey, wave, qkey).
"""

import pandas as pd
import yaml

from subpopdm import io, items, paths


def main() -> None:
    params = yaml.safe_load((paths.ROOT / "params.yaml").read_text())["items"]
    prm = items.ItemParams.from_dict(params)
    atp, vocabulary = items.atp_items(prm)
    gss, _ = items.gss_items(vocabulary)
    df = pd.concat([atp, gss], ignore_index=True)
    io.write_parquet(df, paths.PROCESSED / "items.parquet", keys=["survey", "wave", "qkey"])
    kept = df[df["keep"]]
    print(f"{len(df)} items, {len(kept)} kept")
    print(kept.groupby("survey").size().to_string())


if __name__ == "__main__":
    main()
