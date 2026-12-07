"""Stage `splits`: item and group split assignments for protocols A and B.

Writes data/processed/item_splits.parquet and data/processed/group_splits.parquet.
"""

import duckdb
import yaml

from subpopdm import io, paths, splits


def main() -> None:
    prm = yaml.safe_load((paths.ROOT / "params.yaml").read_text())["splits"]
    items = duckdb.sql(f"select * from '{paths.PROCESSED / 'items.parquet'}'").df()
    groups = duckdb.sql(f"select * from '{paths.PROCESSED / 'groups.parquet'}'").df()
    item_df = splits.item_splits(items, prm)
    group_df = splits.group_splits(groups, prm)
    io.write_parquet(
        item_df, paths.PROCESSED / "item_splits.parquet", keys=["survey", "wave", "qkey"]
    )
    io.write_parquet(group_df, paths.PROCESSED / "group_splits.parquet", keys=["group_id"])
    print(item_df.groupby(["time_split", "stem_split"], dropna=False).size().to_string())
    print(group_df.groupby(["group_role", "group_kind"]).size().to_string())


if __name__ == "__main__":
    main()
