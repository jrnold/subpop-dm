"""Option kinds (substantive, don't know, refused, not applicable) and ordinal positions.

Pew codes refusals as 99, often labeled "Refused" or "Don't know/Refused/Web blank". Explicit
"Not sure" or "Don't know" options shown to respondents have ordinary codes. Both are kept,
as separate non-substantive kinds, and neither is part of an ordinal scale.

Ordinal positions come from ordinal_sets.yaml, a coding of every distinct substantive option
list with three or more options (agent-coded, ambiguous lists reviewed by hand). Lists with two
options are trivially ordered. A list missing from the file, or coded unordered, has no scale.
Within an ordered list, an option coded null is off the scale.
"""

import functools
import math
import re

import yaml

from subpopdm import paths

SUBSTANTIVE = "substantive"
DK = "dk"
REFUSED = "refused"
NOT_APPLICABLE = "na"

_REFUSED = re.compile(r"refus|web blank|no answer|not clear|missing", re.IGNORECASE)
_DK = re.compile(
    r"^\s*(?:not sure|unsure|don[’']?t know|dk\b|no opinion\s*$|can[’']?t say|unclear)",
    re.IGNORECASE,
)
_NA = re.compile(r"^\s*not applicable|does not apply", re.IGNORECASE)
# Codes or labels that mark processing artifacts rather than answers. An item with any of
# these is not a closed multiple-choice question.
_ARTIFACT = re.compile(
    r"response out of range|did not receive|page (?:not )?skipped|did not refuse|"
    r"translation error|not asked",
    re.IGNORECASE,
)


def option_kind(code: float, label: str) -> str:
    """Classify one coded option."""
    if _NA.search(label):
        return NOT_APPLICABLE
    if code >= 99 or _REFUSED.search(label):
        return REFUSED
    if _DK.search(label):
        return DK
    return SUBSTANTIVE


def has_artifact(labels: list[str]) -> bool:
    return any(_ARTIFACT.search(lab) for lab in labels)


def option_key(labels: list[str], kinds: list[str]) -> str:
    """The item's substantive option labels, lowercased and joined with "|"."""
    return "|".join(
        " ".join(lab.lower().split())
        for lab, kind in zip(labels, kinds, strict=True)
        if kind == SUBSTANTIVE
    )


@functools.cache
def ordinal_sets() -> dict[str, list[float | None] | None]:
    """Positions per option key from ordinal_sets.yaml; None for lists coded unordered."""
    entries = yaml.safe_load(paths.ORDINAL_SETS.read_text()) or []
    return {e["key"]: (e["positions"] if e["ordered"] else None) for e in entries}


def ordinal_positions(labels: list[str], kinds: list[str]) -> tuple[bool, list[float]]:
    """Whether the item is on an ordered scale, and a position per option (NaN off the scale,
    and for non-substantive options)."""
    n_sub = sum(k == SUBSTANTIVE for k in kinds)
    if n_sub == 2:
        sub_pos: list[float | None] | None = [1.0, 2.0]
    elif n_sub >= 3:
        sub_pos = ordinal_sets().get(option_key(labels, kinds))
    else:
        sub_pos = None
    if sub_pos is None:
        return False, [math.nan] * len(kinds)
    it = iter(sub_pos)
    out = []
    for k in kinds:
        p = next(it) if k == SUBSTANTIVE else None
        out.append(math.nan if p is None else float(p))
    return True, out
