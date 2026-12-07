"""Evaluation cases: which (item, group) cells each out-of-sample case scores.

``CELL_CASES`` is a DuckDB query giving one row per (cell, case). A cell can be in a protocol A
case and a protocol B case at once. Format it with the paths of the shares, item splits and group
splits tables.
"""

CELL_CASES = """
with cells as (
  select s.survey, s.wave, s.qkey, s.group_id, s.usable, i.stem_split, i.time_split,
         i.repeat_of_train_item, i.protocol_a, i.protocol_b_train, g.group_role, g.group_kind,
         g.in_subpop22
  from '{shares}' s
  join '{items}' i using (survey, wave, qkey)
  join '{groups}' g using (group_id)
),
b as (
  select *, 'B' as protocol, case
    when protocol_b_train and group_role = 'train' then 'B: train'
    when survey = 'ATP' and time_split = 'train' and stem_split = 'val' and group_role = 'train'
      then 'B: same wave, new questions (val)'
    when survey = 'ATP' and time_split = 'train' and stem_split = 'test' and group_role = 'train'
      then 'B: same wave, new questions (test)'
    when protocol_b_train and group_role = 'val' then 'B: same wave, new groups (val)'
    when protocol_b_train and group_role = 'test' and group_kind <> 'intersection'
      then 'B: same wave, new groups (test)'
    when protocol_b_train and group_kind = 'intersection' then 'B: same wave, intersections (test)'
    when survey = 'ATP' and time_split = 'train' and stem_split = 'test' and group_role = 'test'
      then 'B: new questions and new groups (test)'
    when time_split = 'val' and group_role = 'train' then 'B: new wave (val)'
    when time_split = 'test' and group_role = 'train' and not repeat_of_train_item
      then 'B: new wave, novel items (test)'
    when time_split = 'test' and group_role = 'train' and repeat_of_train_item
      then 'B: new wave, repeated items (test)'
    when survey = 'GSS' then 'B: new survey (test)'
    else null end as "case"
  from cells
),
a as (
  select *, 'A' as protocol,
         'A: ' || case when survey = 'GSS' then 'SubPOP-Eval (test)' else 'SubPOP-Train' end
           as "case"
  from cells where protocol_a is not null and in_subpop22
)
select survey, wave, qkey, group_id, usable, protocol, "case" from b where "case" is not null
union all
select survey, wave, qkey, group_id, usable, protocol, "case" from a
"""
