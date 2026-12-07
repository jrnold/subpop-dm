"""Stage `split_report`: counts per evaluation case and leakage checks, as small CSVs in git.

Usable cells have Kish n_eff of at least `shares.min_n_eff`; stored cells are all cells with
at least `shares.min_n_store` respondents. Contains counts only, no shares, so it is safe to commit
under the Pew license.
"""

import duckdb

from subpopdm import cases, paths, splits

CASES = """
select "case", count(distinct survey || wave || qkey) as items,
       count(distinct group_id) filter (where usable) as usable_groups,
       count(*) filter (where usable) as usable_cells, count(*) as stored_cells
from ({cell_cases}) group by 1 order by 1
"""

LEAKS = """
select 'grid stems split across stem splits' as "check", count(*) as n from (
  select survey, wave, i.family_key from '{items}' i join '{all_items}' a using (survey, wave, qkey)
  group by all having count(distinct stem_split) > 1)
union all
select 'components split across stem splits', count(*) from (
  select component from '{items}' group by 1 having count(distinct stem_split) > 1)
union all
select 'new-wave test items repeated from training items',
  count(*) filter (where repeat_of_train_item) from '{items}' where time_split = 'test'
union all
select 'new-wave test items', count(*) from '{items}' where time_split = 'test'
union all
select 'SubPOP-Train qkeys kept by our filters', count(*) from '{items}' where protocol_a = 'train'
"""


def main() -> None:
    out = paths.RESULTS / "splits"
    out.mkdir(parents=True, exist_ok=True)
    fmt = {
        "shares": paths.PROCESSED / "shares.parquet",
        "items": paths.PROCESSED / "item_splits.parquet",
        "groups": paths.PROCESSED / "group_splits.parquet",
        "all_items": paths.PROCESSED / "items.parquet",
    }
    case_counts = duckdb.sql(CASES.format(cell_cases=cases.CELL_CASES.format(**fmt))).df()
    case_counts.to_csv(out / "cases.csv", index=False)
    leaks = duckdb.sql(LEAKS.format(**fmt)).df()
    leaks.to_csv(out / "leakage.csv", index=False)
    groups = duckdb.sql(f"select * from '{fmt['groups']}'").df()
    splits.complement_leaks(groups).to_csv(out / "complements.csv", index=False)
    print(case_counts.to_string(index=False))
    print(leaks.to_string(index=False))


if __name__ == "__main__":
    main()
