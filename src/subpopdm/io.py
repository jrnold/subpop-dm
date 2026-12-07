"""Read and write parquet tables."""

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def write_parquet(df: pd.DataFrame, path: Path, keys: list[str] | None = None) -> None:
    """Write zstd parquet, checking that ``keys`` are unique and non-missing first."""
    if keys:
        if df[keys].isna().any().any():
            raise ValueError(f"{path.name}: missing values in key columns {keys}")
        if df.duplicated(keys).any():
            raise ValueError(f"{path.name}: duplicate keys {keys}")
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), path, compression="zstd")
