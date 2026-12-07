"""Who was asked an item: everyone, a random split, or a subset picked by skip logic.

In ATP files, system-missing means "not asked". A respondent who saw the item and skipped it is
coded 99. So the asked set is the non-missing set, and its pattern tells us the item's universe:

- ``all``: asked of nearly everyone.
- ``split_form``: asked of the forms of a randomization variable (``FORM_W{n}`` and similar).
  The universe is a random half or third of the wave, so the item is kept.
- ``skip_logic``: asked status is determined by another variable's values, such as party
  (``XPARTYSUM``) or an earlier answer. The universe is recorded; the item is dropped unless
  its universe variable is a demographic (``F_*``) and ``items.demographic_skip`` is on, when it
  becomes ``demographic_skip`` and the universe is stated in the item's text.
- ``random_unrecorded``: no variable determines it, but the asked and not-asked respondents
  look alike on demographics. Kept.
- ``unknown``: none of the above. Dropped.
"""

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

ALL = "all"
SPLIT_FORM = "split_form"
SKIP_LOGIC = "skip_logic"
DEMOGRAPHIC_SKIP = "demographic_skip"
RANDOM_UNRECORDED = "random_unrecorded"
UNKNOWN = "unknown"
# DEMOGRAPHIC_SKIP is only assigned when items.demographic_skip is on.
KEEP = frozenset({ALL, SPLIT_FORM, RANDOM_UNRECORDED, DEMOGRAPHIC_SKIP})

_RANDOM_NAME = re.compile(r"^(?:FORM|RAND|XFORM|SPLIT)", re.IGNORECASE)
_RANDOM_LABEL = re.compile(r"random|form\b|split", re.IGNORECASE)
CHECK_VARS = ("F_AGECAT", "F_PARTY_FINAL", "F_EDUCCAT2", "F_GENDER", "F_RACETHNMOD")


@dataclass(frozen=True)
class Universe:
    kind: str
    asked_share: float
    var: str | None = None
    values: tuple[float, ...] = ()
    purity: float | None = None
    max_diff: float | None = None


class WaveCodes:
    """Integer codes for every value-labelled column of a wave, for fast purity checks."""

    def __init__(self, df: pd.DataFrame, labels: dict[str, str], columns: list[str]) -> None:
        self.labels = labels
        self.columns = columns
        self.codes: dict[str, np.ndarray] = {}
        self.levels: dict[str, np.ndarray] = {}
        self.missing: dict[str, np.ndarray] = {}
        for c in columns:
            values = df[c].to_numpy(dtype=float)
            miss = np.isnan(values)
            levels, inv = np.unique(np.where(miss, -1.0, values), return_inverse=True)
            self.codes[c] = inv.astype(np.int64)
            self.levels[c] = levels
            self.missing[c] = miss

    def is_random(self, col: str) -> bool:
        return bool(_RANDOM_NAME.match(col) or _RANDOM_LABEL.search(self.labels.get(col, "")))


def _purity(codes: np.ndarray, n_levels: int, asked: np.ndarray) -> tuple[float, np.ndarray]:
    tab = np.bincount(codes * 2 + asked.astype(np.int64), minlength=2 * n_levels).reshape(-1, 2)
    total = tab.sum()
    purity = float(tab.max(axis=1).sum() / total) if total else 0.0
    asked_levels = tab[:, 1] > tab[:, 0]
    return purity, asked_levels


def detect_universe(
    item: str,
    asked: np.ndarray,
    wave: WaveCodes,
    ask_all_share: float,
    purity_min: float,
    random_max_diff: float,
) -> Universe:
    share = float(asked.mean())
    if share >= ask_all_share:
        return Universe(ALL, share)
    n_not = int((~asked).sum())
    best: tuple[int, float, str, tuple[float, ...]] | None = None
    for col in wave.columns:
        if col == item:
            continue
        miss = wave.missing[col]
        # Same pattern as the item: a sibling, not a cause.
        if np.array_equal(miss, ~asked):
            continue
        # A determining variable is defined for everyone who was asked, and for a fair number
        # of those who weren't.
        if miss[asked].mean() > 0.01 or (~miss[~asked]).sum() < max(20, 0.05 * n_not):
            continue
        keep = ~miss
        codes = wave.codes[col][keep]
        purity, asked_levels = _purity(codes, len(wave.levels[col]), asked[keep])
        if purity < purity_min:
            continue
        priority = 0 if wave.is_random(col) else (1 if col.startswith("F_") else 2)
        values = tuple(float(v) for v in wave.levels[col][asked_levels] if v != -1.0)
        # Prefer a randomization variable, then a demographic, then another item.
        cand = (-priority, purity, col, values)
        if best is None or cand[:2] > best[:2]:
            best = cand
    if best is not None:
        _, purity, col, values = best
        kind = SPLIT_FORM if wave.is_random(col) else SKIP_LOGIC
        return Universe(kind, share, var=col, values=values, purity=purity)
    max_diff = 0.0
    for col in CHECK_VARS:
        if col not in wave.codes:
            continue
        codes, n_levels = wave.codes[col], len(wave.levels[col])
        p_asked = np.bincount(codes[asked], minlength=n_levels) / max(asked.sum(), 1)
        p_not = np.bincount(codes[~asked], minlength=n_levels) / max(n_not, 1)
        max_diff = max(max_diff, float(np.abs(p_asked - p_not).max()))
    kind = RANDOM_UNRECORDED if max_diff <= random_max_diff else UNKNOWN
    return Universe(kind, share, max_diff=max_diff)


MAX_LISTED = 4
REFUSED = "refused"


def is_demographic(var: str | None) -> bool:
    """A universe variable that describes the respondent (``F_*``), not an earlier answer."""
    return bool(var) and var.startswith("F_")


def _noun(var_label: str | None, var: str) -> str:
    """The variable's label without its ``NAME.`` prefix, lower-cased unless it starts with an
    acronym."""
    label = re.sub(r"^\S+\.\s+", "", (var_label or "").strip()) or var
    return label if label[:2].isupper() else label[:1].lower() + label[1:]


def universe_sentence(
    var: str, var_label: str | None, in_universe: list[float], levels: dict[float, str]
) -> str | None:
    """A sentence saying who was asked: ``Asked only of respondents whose party lean is The
    Democratic Party.`` ``levels`` maps every code of the variable to its label; the
    complement ("is not ...") is used when it is shorter. None if neither list is short."""
    asked = [levels[v] for v in in_universe if v in levels]
    if not asked or len(asked) != len(in_universe):
        return None
    rest = [lab for v, lab in levels.items() if v not in in_universe and lab.lower() != REFUSED]
    noun = _noun(var_label, var)
    if {lab.lower() for lab in levels.values()} <= {"yes", "no", REFUSED}:
        return f"Asked only of respondents whose answer to the {noun} question is {_join(asked)}."
    if len(asked) <= MAX_LISTED:
        return f"Asked only of respondents whose {noun} is {_join(asked)}."
    if rest and len(rest) < len(asked) and len(rest) <= MAX_LISTED:
        return f"Asked only of respondents whose {noun} is not {_join(rest)}."
    return None


def _join(labels: list[str]) -> str:
    if len(labels) <= 2:
        return " or ".join(labels)
    return ", ".join(labels[:-1]) + ", or " + labels[-1]
