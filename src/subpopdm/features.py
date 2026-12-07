"""Text for the frozen encoder: question text, answer labels and group descriptions."""

import pandas as pd

from subpopdm.groups import OVERALL

# How each attribute is named in a group description.
ATTRIBUTE_NAMES = {
    "AGE": "Age",
    "SEX": "Sex",
    "EDUCATION": "Education",
    "CREGION": "Region",
    "POLPARTY": "Political party",
    "POLIDEOLOGY": "Political ideology",
    "INCOME": "Income",
    "RELIG": "Religion",
    "RACE": "Race or ethnicity",
}


def label_key(label: str) -> str:
    """Normalized answer label, the key for option embeddings."""
    return " ".join(label.lower().split())


def group_text(group_id: str) -> str:
    """A plain description: ``Political party: Democrat; Age: 18-29``."""
    if group_id == OVERALL:
        return "All U.S. adults"
    parts = []
    for part in group_id.split("&"):
        attr, level = part.split("=", 1)
        parts.append(f"{ATTRIBUTE_NAMES[attr]}: {level}")
    return "; ".join(parts)


def option_labels(items: pd.DataFrame) -> list[str]:
    """Distinct normalized substantive labels over the kept items, sorted."""
    labels = {
        label_key(lab)
        for labs, kinds in zip(items["option_labels"], items["option_kinds"], strict=True)
        for lab, kind in zip(labs, kinds, strict=True)
        if kind == "substantive"
    }
    return sorted(labels)
