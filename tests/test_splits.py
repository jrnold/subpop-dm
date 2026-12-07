import pandas as pd

from subpopdm import splits

KINDS = ["substantive", "substantive", "refused"]

PRM = {
    "seed": 1,
    "stem_fractions": [0.8, 0.1, 0.1],
    "train_max_wave": 10,
    "val_waves": [11],
    "test_min_wave": 12,
    "heldout_attributes": {"val": ["INCOME"], "test": ["AGE"]},
    "heldout_levels": {"test": {"CREGION": ["Midwest", "West"]}},
}


def _items():
    rows = [
        {
            "survey": "ATP",
            "wave": w,
            "qkey": f"{fam}_{sub}_W{w}",
            "family_key": fam,
            "text_clean": f"question {fam} {sub}",
            "option_labels": ["Yes", "No", "Refused"],
            "option_kinds": KINDS,
            "keep": True,
            "in_subpop_train": w == 5,
        }
        for w in (5, 6, 11, 12)
        for fam in ("A", "B", "C", "D")
        for sub in ("a", "b")
    ]
    # Same text and substantive options as family A (refusal label differs), different name: must
    # land with A.
    rows.append(
        {
            "survey": "ATP",
            "wave": 6,
            "qkey": "RENAMED_W6",
            "family_key": "RENAMED",
            "text_clean": "question A a",
            "option_labels": ["Yes", "No", "Don't know/Refused/Web blank"],
            "option_kinds": KINDS,
            "keep": True,
            "in_subpop_train": False,
        }
    )
    return pd.DataFrame(rows)


def test_families_and_text_duplicates_stay_together():
    out = splits.item_splits(_items(), PRM, pairs=[])
    assert out.groupby("family_key")["stem_split"].nunique().max() == 1
    a = out.loc[out["family_key"] == "A", "stem_split"].iloc[0]
    assert out.loc[out["qkey"] == "RENAMED_W6", "stem_split"].item() == a


def test_time_split_and_repeats():
    out = splits.item_splits(_items(), PRM, pairs=[])
    assert set(out.loc[out["wave"] == 12, "time_split"]) == {"test"}
    assert out.loc[out["wave"] == 12, "repeat_of_train_wave"].all()
    assert not out.loc[out["wave"] <= 10, "repeat_of_train_wave"].any()


def test_group_roles_and_complements():
    ids = [
        "Overall",
        "AGE=18-29",
        "INCOME=Less than $30,000",
        "CREGION=Midwest",
        "CREGION=West",
        "CREGION=South",
        "CREGION=Northeast",
        "POLPARTY=Democrat&AGE=18-29",
    ]
    groups = pd.DataFrame(
        {
            "group_id": ids,
            "attributes": [
                [] if g == "Overall" else [p.split("=")[0] for p in g.split("&")] for g in ids
            ],
            "n_attributes": [0 if g == "Overall" else g.count("&") + 1 for g in ids],
        }
    )
    roles = splits.group_splits(groups, PRM).set_index("group_id")["group_role"]
    assert roles["Overall"] == "train"
    assert roles["AGE=18-29"] == "test"
    assert roles["INCOME=Less than $30,000"] == "val"
    assert roles["CREGION=West"] == "test"
    assert roles["CREGION=South"] == "train"
    assert roles["POLPARTY=Democrat&AGE=18-29"] == "test"
    leaks = splits.complement_leaks(splits.group_splits(groups, PRM))
    region = leaks.set_index("attribute").loc["CREGION"]
    assert not region["single_level_determined"]


def test_near_duplicate_pairs_merge_families():
    items = _items()
    out = splits.item_splits(items, PRM, pairs=[("ATP:5:B_a_W5", "ATP:12:C_b_W12")])
    comp = out.set_index("qkey")["component"]
    assert comp["B_a_W5"] == comp["C_b_W12"]
    assert comp["C_a_W6"] == comp["B_b_W6"]  # whole families merge
    base = splits.item_splits(items, PRM, pairs=[]).set_index("qkey")["component"]
    assert base["B_a_W5"] != base["C_b_W12"]
