"""Group definitions: SubPOP's 8 attributes at every level, plus age, plus intersections.

Group ids are ``ATTRIBUTE=Level`` (``POLPARTY=Democrat``), ``Overall``, or two of those joined
with ``&`` for an intersection. Level names follow SubPOP's where SubPOP has the group.
"""

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

OVERALL = "Overall"


@dataclass(frozen=True)
class Attribute:
    name: str
    columns: tuple[str, ...]  # first one present in the wave is used
    levels: dict[str, tuple[int, ...]]  # level -> codes, for the first column
    alt_levels: dict[str, dict[str, tuple[int, ...]]] | None = None  # per other column


ATP_ATTRIBUTES: tuple[Attribute, ...] = (
    Attribute("AGE", ("F_AGECAT",), {"18-29": (1,), "30-49": (2,), "50-64": (3,), "65+": (4,)}),
    Attribute("SEX", ("F_SEX", "F_GENDER"), {"Male": (1,), "Female": (2,)}),
    Attribute(
        "EDUCATION",
        ("F_EDUCCAT2",),
        {
            "Less than high school": (1,),
            "High school graduate": (2,),
            "Some college, no degree": (3,),
            "Associate's degree": (4,),
            "College graduate/some postgrad": (5,),
            "Postgraduate": (6,),
        },
    ),
    Attribute(
        "CREGION", ("F_CREGION",), {"Northeast": (1,), "Midwest": (2,), "South": (3,), "West": (4,)}
    ),
    Attribute(
        "POLPARTY",
        ("F_PARTY_FINAL",),
        {"Republican": (1,), "Democrat": (2,), "Independent": (3,), "Something else": (4,)},
    ),
    Attribute(
        "POLIDEOLOGY",
        ("F_IDEO",),
        {
            "Very conservative": (1,),
            "Conservative": (2,),
            "Moderate": (3,),
            "Liberal": (4,),
            "Very liberal": (5,),
        },
    ),
    # SubPOP's income bands and its mapping from each income variable to them.
    Attribute(
        "INCOME",
        ("F_INCOME", "F_INC_SDT1"),
        {
            "Less than $30,000": (1, 2, 3),
            "$30,000-$50,000": (4, 5),
            "$50,000-$75,000": (6,),
            "$75,000-$100,000": (7,),
            "$100,000 or more": (8, 9),
        },
        alt_levels={
            "F_INC_SDT1": {
                "Less than $30,000": (1,),
                "$30,000-$50,000": (2, 3),
                "$50,000-$75,000": (4, 5, 6),
                "$75,000-$100,000": (7, 8),
                "$100,000 or more": (9,),
            }
        },
    ),
    Attribute(
        "RELIG",
        ("F_RELIG",),
        {
            "Protestant": (1,),
            "Roman Catholic": (2,),
            "Mormon": (3,),
            "Orthodox": (4,),
            "Jewish": (5,),
            "Muslim": (6,),
            "Buddhist": (7,),
            "Hindu": (8,),
            "Atheist": (9,),
            "Agnostic": (10,),
            "Other": (11,),
            "Nothing in particular": (12,),
        },
    ),
    Attribute(
        "RACE",
        ("F_RACETHNMOD",),
        {"White": (1,), "Black": (2,), "Hispanic": (3,), "Other": (4,), "Asian": (5,)},
    ),
)

# The first few characters of each code's value label, checked on every wave so that a coding
# change fails loudly instead of silently mislabelling a group.
ATP_LABEL_CHECK: dict[str, dict[int, str]] = {
    "F_AGECAT": {1: "18-29", 2: "30-49", 3: "50-64", 4: "65+"},
    "F_SEX": {1: "male", 2: "female"},
    "F_GENDER": {1: "a man", 2: "a woman"},
    "F_EDUCCAT2": {
        1: "less than",
        2: "high school",
        3: "some college",
        4: "associate",
        5: "college grad",
        6: "postgrad",
    },
    "F_CREGION": {1: "northeast", 2: "midwest", 3: "south", 4: "west"},
    "F_PARTY_FINAL": {1: "republican", 2: "democrat", 3: "independent", 4: "something"},
    "F_IDEO": {1: "very conserv", 2: "conserv", 3: "moderate", 4: "liberal", 5: "very lib"},
    "F_INCOME": {1: "less than $10", 3: "$20,000", 8: "$100,000", 9: "$150,000"},
    "F_INC_SDT1": {1: "less than $30", 2: "$30,000", 9: "$100,000"},
    "F_RELIG": {1: "protestant", 2: "roman catholic", 3: "mormon", 9: "atheist", 12: "nothing"},
    "F_RACETHNMOD": {1: "white", 2: "black", 3: "hispanic", 4: "other", 5: "asian"},
}

SUBPOP_22: frozenset[str] = frozenset(
    f"{a}={lvl}"
    for a, lvls in {
        "CREGION": ["Northeast", "South"],
        "EDUCATION": ["College graduate/some postgrad", "Less than high school"],
        "SEX": ["Male", "Female"],
        "POLIDEOLOGY": ["Liberal", "Conservative", "Moderate"],
        "INCOME": ["$100,000 or more", "Less than $30,000"],
        "POLPARTY": ["Democrat", "Republican"],
        "RACE": ["Black", "White", "Asian", "Hispanic"],
        "RELIG": ["Protestant", "Jewish", "Hindu", "Atheist", "Muslim"],
    }.items()
    for lvl in lvls
)


def check_labels(column: str, value_labels: dict[float, str]) -> None:
    for code, prefix in ATP_LABEL_CHECK.get(column, {}).items():
        label = str(value_labels.get(float(code), "")).strip().lower()
        if not label.startswith(prefix):
            raise ValueError(
                f"{column} code {code}: label {label!r} does not start with {prefix!r}"
            )


def atp_masks(df: pd.DataFrame, value_labels: dict[str, dict]) -> dict[str, np.ndarray]:
    """Membership mask for every single-attribute group present in a wave, plus Overall."""
    masks = {OVERALL: np.ones(len(df), dtype=bool)}
    for attr in ATP_ATTRIBUTES:
        col = next((c for c in attr.columns if c in df.columns), None)
        if col is None:
            continue
        check_labels(col, value_labels.get(col, {}))
        levels = attr.levels
        if col != attr.columns[0] and attr.alt_levels:
            levels = attr.alt_levels[col]
        values = df[col].to_numpy(dtype=float)
        for level, codes in levels.items():
            masks[f"{attr.name}={level}"] = np.isin(values, codes)
    return masks


def add_intersections(
    masks: dict[str, np.ndarray], pairs: list[list[str]]
) -> dict[str, np.ndarray]:
    out = dict(masks)
    for a, b in pairs:
        left = [g for g in masks if g.startswith(f"{a}=")]
        right = [g for g in masks if g.startswith(f"{b}=")]
        for ga, gb in itertools.product(left, right):
            out[f"{ga}&{gb}"] = masks[ga] & masks[gb]
    return out


def membership(masks: dict[str, np.ndarray]) -> tuple[list[str], sparse.csr_matrix]:
    ids = list(masks)
    G = sparse.csr_matrix(np.column_stack([masks[g] for g in ids]).astype(np.float32))
    return ids, G


def group_table(ids: list[str]) -> pd.DataFrame:
    rows = []
    for gid in ids:
        parts = [] if gid == OVERALL else [p.split("=", 1) for p in gid.split("&")]
        rows.append(
            {
                "group_id": gid,
                "attributes": [p[0] for p in parts],
                "levels": [p[1] for p in parts],
                "n_attributes": len(parts),
                "in_subpop22": gid in SUBPOP_22,
            }
        )
    return pd.DataFrame(rows)


# GSS 2022, following SubPOP's GSS_VALUE_TO_LABEL_MAP, plus age bands, Midwest and West
# (which SubPOP's map has), and Independent (party ID 2-4, which includes leaners).
GSS_LEVELS: dict[str, tuple[str, dict[str, tuple[int, ...]]]] = {
    "CREGION": (
        "region",
        {"Northeast": (1, 2), "Midwest": (3, 4), "South": (5, 6, 7), "West": (8, 9)},
    ),
    "EDUCATION": (
        "educ",
        {
            "College graduate/some postgrad": (16, 17, 18, 19, 20),
            "Less than high school": tuple(range(12)),
        },
    ),
    "SEX": ("sexnow1", {"Male": (1,), "Female": (2,)}),
    "POLIDEOLOGY": (
        "polviews",
        {"Liberal": (1, 2, 3), "Moderate": (4,), "Conservative": (5, 6, 7)},
    ),
    "INCOME": (
        "income16",
        {"$100,000 or more": (22, 23, 24, 25, 26), "Less than $30,000": tuple(range(1, 16))},
    ),
    "POLPARTY": ("partyid", {"Democrat": (0, 1), "Independent": (2, 3, 4), "Republican": (5, 6)}),
    "RELIG": (
        "relig",
        {"Protestant": (1,), "Jewish": (3,), "Atheist": (4,), "Hindu": (7,), "Muslim": (9,)},
    ),
}
GSS_RACE = {"White": (1,), "Black": (2,), "Asian": tuple(range(4, 11)), "Hispanic": (16,)}
GSS_AGE = {"18-29": (18, 29), "30-49": (30, 49), "50-64": (50, 64), "65+": (65, 200)}
GSS_COLUMNS = ["age", *(c for c, _ in GSS_LEVELS.values())] + [
    f"raceacs{c}" for codes in GSS_RACE.values() for c in codes
]


def gss_masks(df: pd.DataFrame) -> dict[str, np.ndarray]:
    def numeric(col: str) -> np.ndarray:
        return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)

    masks = {OVERALL: np.ones(len(df), dtype=bool)}
    age = numeric("age")
    for level, (lo, hi) in GSS_AGE.items():
        masks[f"AGE={level}"] = (age >= lo) & (age <= hi)
    for attr, (col, levels) in GSS_LEVELS.items():
        values = numeric(col)
        for level, codes in levels.items():
            masks[f"{attr}={level}"] = np.isin(values, codes)
    for level, codes in GSS_RACE.items():
        masks[f"RACE={level}"] = np.any([numeric(f"raceacs{c}") == 1 for c in codes], axis=0)
    return masks
