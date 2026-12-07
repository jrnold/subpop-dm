"""Build the item table: one row per survey question, with text, options and filters."""

import json
import re
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
import pyreadstat

from subpopdm import options, paths, text, universe

_ADMIN = re.compile(
    r"^(?:QKEY|INTERVIEW_|DEVICE_TYPE|LANG_W|FORM|WEIGHT|F_|X[A-Z]|SAMPLE|MODE_|DOV_|DATE|"
    r"COMPLETE|SURVEY_|TOTAL|DUR)|_OE\d*(?:_|$)|_REFUSED|_OTH(?:ER)?_|_TEXT|_CODE",
    re.IGNORECASE,
)
_SUFFIX = re.compile(r"_W(\d+)$", re.IGNORECASE)
_GRID = re.compile(r"_[a-z]{1,2}$")
_FORM_VARIANT = re.compile(r"F\d$")


@dataclass(frozen=True)
class ItemParams:
    exclude_waves: frozenset[int]
    max_options: int
    min_options: int
    ask_all_share: float
    universe_purity: float
    random_max_diff: float
    exclude_prefixes: tuple[str, ...]
    demographic_skip: bool = False
    demographic_skip_min_asked: float = 0.02

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ItemParams":
        return cls(
            exclude_waves=frozenset(d["exclude_waves"]),
            max_options=d["max_substantive_options"],
            min_options=d["min_substantive_options"],
            ask_all_share=d["ask_all_share"],
            universe_purity=d["universe_purity"],
            random_max_diff=d["random_max_diff"],
            exclude_prefixes=tuple(p.upper() for p in d["exclude_prefixes"]),
            demographic_skip=bool(d.get("demographic_skip", False)),
            demographic_skip_min_asked=float(d.get("demographic_skip_min_asked", 0.02)),
        )


def base_key(qkey: str) -> str:
    return _SUFFIX.sub("", qkey)


def stem_key(qkey: str) -> str:
    return _GRID.sub("", base_key(qkey))


def weight_column(wave: int, columns: list[str]) -> str | None:
    name = f"WEIGHT_W{wave}"
    return name if name in columns else None


def _family_keys(stems: pd.Series) -> pd.Series:
    """Merge split-form variants (``POLICE3F1``, ``POLICE3F2``) into one family per wave."""
    roots = stems.str.replace(_FORM_VARIANT, "", regex=True)
    variant = stems.str.contains(_FORM_VARIANT)
    n_variants = stems.where(variant).groupby(roots).transform("nunique")
    return roots.where(variant & (n_variants > 1), stems)


def _row_base(survey: str, wave: int, qkey: str) -> dict[str, Any]:
    return {
        "survey": survey,
        "wave": wave,
        "qkey": qkey,
        "base_key": base_key(qkey) if survey == "ATP" else qkey,
        "stem_key": stem_key(qkey) if survey == "ATP" else qkey,
    }


def _options_row(codes: list[float], labels: list[str]) -> dict[str, Any]:
    kinds = [options.option_kind(c, lab) for c, lab in zip(codes, labels, strict=True)]
    sub = [lab for lab, k in zip(labels, kinds, strict=True) if k == options.SUBSTANTIVE]
    is_ordinal, positions = options.ordinal_positions(labels, kinds)
    return {
        "option_codes": codes,
        "option_labels": labels,
        "option_kinds": kinds,
        "n_options": len(codes),
        "n_substantive": len(sub),
        "is_ordinal": is_ordinal,
        "ordinal_positions": positions,
    }


def atp_wave_items(
    wave: int, prm: ItemParams, vocabulary: text.Vocabulary, subpop_train: set[str]
) -> list[dict[str, Any]]:
    df, meta = pyreadstat.read_sav(paths.atp_file(wave))
    cols = list(meta.column_names)
    labels = meta.column_names_to_labels
    vlabels = meta.variable_value_labels
    weight = weight_column(wave, cols)
    labelled = [c for c in cols if c in vlabels]
    codes = universe.WaveCodes(df, {c: labels.get(c) or "" for c in cols}, labelled)
    rows = []
    for qkey in cols:
        m = _SUFFIX.search(qkey)
        if m is None or int(m.group(1)) != wave or _ADMIN.search(qkey):
            continue
        parsed = text.parse_label(qkey, labels.get(qkey) or "")
        row = _row_base("ATP", wave, qkey)
        vl = vlabels.get(qkey)
        row |= {
            "raw_label": parsed.raw,
            "stem_text": parsed.stem,
            "item_text": parsed.item,
            "text_clean": text.clean_text(parsed, vocabulary),
            "label_truncated": parsed.truncated,
            "piped": parsed.piped,
            "in_subpop_train": qkey in subpop_train,
        }
        drop: list[str] = []
        if wave in prm.exclude_waves:
            drop.append("excluded_wave")
        if weight is None:
            drop.append("no_wave_weight")
        if base_key(qkey).upper().startswith(prm.exclude_prefixes):
            drop.append("excluded_prefix")
        if not vl:
            drop.append("no_value_labels")
            row |= _options_row([], [])
        else:
            c_list = sorted(float(c) for c in vl)
            l_list = [str(vl[c]).strip() for c in sorted(vl)]
            row |= _options_row(c_list, l_list)
            if options.has_artifact(l_list):
                drop.append("artifact_codes")
            if any("redact" in lab.lower() for lab in l_list):
                drop.append("redacted")
            if row["n_substantive"] > prm.max_options:
                drop.append("too_many_options")
            if row["n_substantive"] < prm.min_options:
                drop.append("too_few_options")
            values = df[qkey].to_numpy(dtype=float)
            if not np.isin(values[~np.isnan(values)], c_list).all():
                drop.append("unlabelled_values")
        if parsed.piped:
            drop.append("piped_text")
        if not parsed.stem:
            drop.append("no_text")
        asked = df[qkey].notna().to_numpy()
        if asked.sum() == 0:
            drop.append("never_asked")
            u = universe.Universe(universe.UNKNOWN, 0.0)
        else:
            u = universe.detect_universe(
                qkey, asked, codes, prm.ask_all_share, prm.universe_purity, prm.random_max_diff
            )
        if (
            prm.demographic_skip
            and u.kind == universe.SKIP_LOGIC
            and universe.is_demographic(u.var)
            and u.asked_share >= prm.demographic_skip_min_asked
        ):
            levels = {float(k): str(v).strip() for k, v in (vlabels.get(u.var) or {}).items()}
            sentence = universe.universe_sentence(u.var, labels.get(u.var), list(u.values), levels)
            if sentence:
                u = replace(u, kind=universe.DEMOGRAPHIC_SKIP)
                row["text_clean"] = f"{sentence} {row['text_clean']}"
        if u.kind not in universe.KEEP:
            drop.append(u.kind)
        row |= {
            "universe": u.kind,
            "asked_share": u.asked_share,
            "universe_var": u.var,
            "universe_values": list(u.values),
            "universe_var_label": (labels.get(u.var) or "") if u.var else None,
            "n_asked": int(asked.sum()),
            "drop_reasons": drop,
            "keep": not drop,
        }
        rows.append(row)
    if rows:
        stems = pd.Series([r["stem_key"] for r in rows])
        for r, fam in zip(rows, _family_keys(stems), strict=True):
            r["family_key"] = fam
    return rows


def atp_items(prm: ItemParams) -> tuple[pd.DataFrame, text.Vocabulary]:
    waves = paths.atp_waves()
    all_labels = []
    for w in waves:
        _, meta = pyreadstat.read_sav(paths.atp_file(w), metadataonly=True)
        all_labels.extend(v or "" for v in meta.column_names_to_labels.values())
    vocabulary = text.case_vocabulary(all_labels)
    parsed = json.loads(paths.SUBPOP_TRAIN_QKEYS.read_text())
    subpop_train = {q for qs in parsed.values() for q in qs}
    rows = []
    for w in waves:
        rows.extend(atp_wave_items(w, prm, vocabulary, subpop_train))
    return pd.DataFrame(rows), vocabulary


# GSS extended missing values (Stata ".d", ".r", ...), read with user_missing=True.
GSS_DK = ("d",)
GSS_REFUSED = ("r", "n", "s")
GSS_DK_CODE = -1.0
GSS_REFUSED_CODE = -2.0


def gss_code_map(qkey: str, option_list: list[str], values: pd.Series, vl: dict) -> dict:
    """Map GSS response values to option codes.

    SubPOP's option list gives the substantive labels in order, plus "Refused" last. The first
    K numeric codes (from the value labels and the data) are the substantive options. Numeric
    codes beyond those, and the extended missing values for "don't know" and "refused", are
    non-substantive.
    """
    sub_labels = [o for o in option_list if o.strip().lower() != "refused"]
    numeric = {float(c) for c in vl if not isinstance(c, str)}
    numeric |= {float(v) for v in values if not isinstance(v, str) and pd.notna(v)}
    numeric_sorted = sorted(numeric)
    k = len(sub_labels)
    if len(numeric_sorted) < k:
        raise ValueError(f"{qkey}: {len(numeric_sorted)} numeric codes for {k} options")
    mapping: dict[Any, tuple[float, str, str]] = {}
    for c, lab in zip(numeric_sorted[:k], sub_labels, strict=True):
        mapping[c] = (c, lab, options.SUBSTANTIVE)
    # Extra numeric codes are non-substantive ("refused" in a few items); they merge into the
    # same "don't know" and "refused" options as the extended missing values.
    for c in numeric_sorted[k:]:
        lab = str(vl.get(c, vl.get(int(c), "")))
        if "refus" in lab.lower():
            mapping[c] = (GSS_REFUSED_CODE, "Refused", options.REFUSED)
        else:
            mapping[c] = (GSS_DK_CODE, "Don't know", options.DK)
    for v in GSS_DK:
        mapping[v] = (GSS_DK_CODE, "Don't know", options.DK)
    for v in GSS_REFUSED:
        mapping[v] = (GSS_REFUSED_CODE, "Refused", options.REFUSED)
    return mapping


def _gss_option_order(t: tuple[float, str, str]) -> tuple[bool, float]:
    # Substantive options first in code order, then "don't know" (-1), then refused (-2).
    code = t[0] if t[0] >= 0 else 1e6 - t[0]
    return (t[2] != options.SUBSTANTIVE, code)


def gss_items(vocabulary: text.Vocabulary) -> tuple[pd.DataFrame, dict[str, dict]]:
    refined = json.loads(paths.GSS_REFINED.read_text())
    _, header = pyreadstat.read_dta(paths.GSS_FILE, metadataonly=True)
    present = set(header.column_names)
    qkeys = [q for q in refined if q in present]
    df, meta = pyreadstat.read_dta(paths.GSS_FILE, usecols=qkeys, user_missing=True)
    rows, maps = [], {}
    for q in refined:
        if q not in present:
            # SubPOP-Eval lists a few variables that aren't in the public 2022 release.
            rows.append(
                _row_base("GSS", 2022, q) | {"keep": False, "drop_reasons": ["missing_in_file"]}
            )
            continue
        entry = refined[q]
        mapping = gss_code_map(
            q, entry["option_list"], df[q], meta.variable_value_labels.get(q, {})
        )
        maps[q] = mapping
        # One option per code, in code order with substantive first.
        opts = sorted(set(mapping.values()), key=_gss_option_order)
        codes = [t[0] for t in opts]
        labels_ = [t[1] for t in opts]
        kinds = [t[2] for t in opts]
        is_ordinal, positions = options.ordinal_positions(labels_, kinds)
        asked = df[q].isin(list(mapping)).to_numpy()
        row = _row_base("GSS", 2022, q)
        row |= {
            "raw_label": entry["original_qbody"],
            "stem_text": entry["original_qbody"],
            "item_text": None,
            "text_clean": text.clean_plain(entry["original_qbody"], vocabulary),
            "text_subpop": entry["refined_qbody"],
            "label_truncated": False,
            "piped": False,
            "in_subpop_train": False,
            "option_codes": codes,
            "option_labels": labels_,
            "option_kinds": kinds,
            "n_options": len(codes),
            "n_substantive": kinds.count(options.SUBSTANTIVE),
            "is_ordinal": is_ordinal,
            "ordinal_positions": positions,
            "universe": universe.SPLIT_FORM,
            "asked_share": float(asked.mean()),
            "universe_var": None,
            "universe_values": [],
            "universe_var_label": None,
            "n_asked": int(asked.sum()),
            "drop_reasons": [],
            "keep": True,
            "family_key": q,
        }
        rows.append(row)
    return pd.DataFrame(rows), maps
