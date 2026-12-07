"""Rule-based cleanup of Pew ATP variable labels into question text.

A raw label looks like ``PRIPRES_RA_W120. How much of a priority ...?    Addressing issues``:
the qkey, a period, the question stem, four or more spaces, and the grid item. Newer waves put
the item first: ``ENV2_a_W169. More offshore drilling // Do you favor or oppose ...``. Labels
are cut at 256 characters by the file format.
"""

import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

LABEL_LIMIT = 256
_ITEM_SEP = re.compile(r"\s{3,}")
_ITEM_FIRST = re.compile(r"\s+//\s+")
_ELLIPSIS = re.compile(r"\s*(?:\.\s?\.\s?\.|…)\s*")
_BRACKETS = re.compile(r"\[([^\[\]]*)\]")
_CAPS_WORD = re.compile(r"\b[A-Z][A-Z'’]{2,}\b")
_POSSESSIVE = re.compile(r"([’'])S$")
# A word in mid-sentence: after a lowercase letter or a comma and a space. Sentence-initial
# words are skipped, since they are capitalized whatever they are.
_MID_WORD = re.compile(r"(?<=[a-z,;] )[A-Za-z][a-z']{2,}\b")
_SPACE = re.compile(r"\s+")
# Text that pipes in an earlier answer, which a stand-alone question can't show.
_PIPED = re.compile(r"\[INSERT|<INSERT|\{|you said|you mentioned|your answer", re.IGNORECASE)


@dataclass(frozen=True)
class ParsedLabel:
    raw: str
    stem: str
    item: str | None
    truncated: bool
    piped: bool


def parse_label(qkey: str, label: str) -> ParsedLabel:
    """Split a raw label into its stem and grid item, dropping the qkey prefix."""
    raw = label or ""
    body = raw.strip()
    for prefix in (qkey, qkey.upper(), qkey.lower()):
        if body.startswith(prefix):
            body = body[len(prefix) :].lstrip(" .:")
            break
    else:
        body = re.sub(r"^[A-Za-z0-9_]+\.\s*", "", body)
    if _ITEM_FIRST.search(body):
        # Newer waves: "item // stem".
        item_part, stem = (x.strip() for x in _ITEM_FIRST.split(body, maxsplit=1))
        item = item_part or None
    else:
        parts = _ITEM_SEP.split(body, maxsplit=1)
        stem = parts[0].strip()
        item = parts[1].strip() if len(parts) > 1 and parts[1].strip() else None
    return ParsedLabel(
        raw=raw,
        stem=stem,
        item=item,
        truncated=len(raw) >= LABEL_LIMIT - 1,
        piped=bool(_PIPED.search(body)),
    )


Vocabulary = Mapping[str, str]


def case_vocabulary(labels: Iterable[str], min_count: int = 2) -> Vocabulary:
    """The usual casing of each word seen mid-sentence at least ``min_count`` times.

    Maps the lowercase form to the most common written form: "not" -> "not", "republican" ->
    "Republican". An ALL-CAPS word in the vocabulary is emphasis and takes its usual form
    ("NOT" -> "not", "REPUBLICAN" -> "Republican"). One that isn't in it is probably an acronym
    ("NATO", "COVID") and is left alone.
    """
    forms: dict[str, Counter[str]] = {}
    for label in labels:
        for word in _MID_WORD.findall(label or ""):
            forms.setdefault(word.lower(), Counter())[word] += 1
    return {key: c.most_common(1)[0][0] for key, c in forms.items() if c.total() >= min_count}


def _clean_part(text: str, vocabulary: Vocabulary) -> str:
    text = _BRACKETS.sub(r"\1", text)
    text = _ELLIPSIS.sub(" ", text)

    def usual_case(m: re.Match[str]) -> str:
        word = m.group(0)
        # "TRUMP’S" is looked up as "trump" and written "Trump’s".
        base, suffix = word, ""
        if pm := _POSSESSIVE.search(word):
            base, suffix = word[: pm.start()], pm.group(1) + "s"
        form = vocabulary.get(base.lower())
        return form + suffix if form else word

    text = _CAPS_WORD.sub(usual_case, text)
    text = _SPACE.sub(" ", text).strip()
    return re.sub(r"\s+([?.,:;])", r"\1", text)


def clean_plain(text: str, vocabulary: Vocabulary) -> str:
    """Clean question text that has no qkey prefix or grid separator (GSS)."""
    return _clean_part(text, vocabulary)


def clean_text(parsed: ParsedLabel, vocabulary: Vocabulary) -> str:
    """Stand-alone question text, with survey artifacts removed.

    Grid items are joined to their stem: "stem? item" when the stem ends a sentence, and
    "stem: item" otherwise.
    """
    stem = _clean_part(parsed.stem, vocabulary)
    if parsed.item is None:
        return stem
    item = _clean_part(parsed.item, vocabulary)
    stem = stem.rstrip(" :")
    sep = " " if stem.endswith(("?", ".")) else ": "
    return f"{stem}{sep}{item}"
