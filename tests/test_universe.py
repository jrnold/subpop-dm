import numpy as np
import pandas as pd

from subpopdm import items, universe


def _wave(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    form = rng.integers(1, 3, n).astype(float)
    party = rng.integers(1, 5, n).astype(float)
    df = pd.DataFrame({"FORM_W1": form, "F_PARTY_FINAL": party, "F_AGECAT": rng.integers(1, 5, n)})
    df["SPLIT_W1"] = np.where(form == 1, 1.0, np.nan)
    df["REPONLY_W1"] = np.where(party == 1, 2.0, np.nan)
    df["ALL_W1"] = 1.0
    keep = rng.random(n) < 0.5
    df["RAND_W1x"] = np.where(keep, 1.0, np.nan)
    labels = dict.fromkeys(df.columns, "")
    return df, universe.WaveCodes(df, labels, list(df.columns))


def _detect(df, codes, col):
    return universe.detect_universe(col, df[col].notna().to_numpy(), codes, 0.98, 0.99, 0.04)


def test_ask_all():
    df, codes = _wave()
    assert _detect(df, codes, "ALL_W1").kind == universe.ALL


def test_split_form():
    df, codes = _wave()
    u = _detect(df, codes, "SPLIT_W1")
    assert u.kind == universe.SPLIT_FORM
    assert u.var == "FORM_W1"
    assert u.values == (1.0,)


def test_skip_logic_on_demographic():
    df, codes = _wave()
    u = _detect(df, codes, "REPONLY_W1")
    assert u.kind == universe.SKIP_LOGIC
    assert u.var == "F_PARTY_FINAL"


def test_random_without_variable():
    df, codes = _wave()
    assert _detect(df, codes, "RAND_W1x").kind == universe.RANDOM_UNRECORDED


LEVELS = {1.0: "Yes", 2.0: "No", 99.0: "Refused"}


def test_universe_sentence_lists_the_asked_values():
    s = universe.universe_sentence("F_HISP", "Hispanic identification", [1.0], LEVELS)
    assert s == (
        "Asked only of respondents whose answer to the hispanic identification question is Yes."
    )


def test_universe_sentence_strips_the_name_prefix_and_keeps_acronyms():
    s = universe.universe_sentence("F_REG", "REG.   Voter registration", [1.0], {1.0: "Certain"})
    assert s == "Asked only of respondents whose voter registration is Certain."
    s = universe.universe_sentence("F_USR_SELFID", "USR self-identity", [2.0], {2.0: "Rural"})
    assert "whose USR self-identity is Rural" in s


def test_universe_sentence_joins_with_or_and_uses_the_shorter_complement():
    levels = {float(i): f"L{i}" for i in range(1, 8)} | {99.0: "Refused"}
    assert universe.universe_sentence("F_X", "X", [1.0, 2.0], levels).endswith("is L1 or L2.")
    assert universe.universe_sentence("F_X", "X", [1.0, 2.0, 3.0], levels).endswith(
        "L1, L2, or L3."
    )
    many = [float(i) for i in range(1, 7)]
    assert universe.universe_sentence("F_X", "X", many, levels).endswith("is not L7.")


def test_universe_sentence_gives_up_on_long_lists_and_unknown_codes():
    levels = {float(i): f"L{i}" for i in range(1, 12)}
    assert universe.universe_sentence("F_X", "X", [float(i) for i in range(1, 7)], levels) is None
    assert universe.universe_sentence("F_X", "X", [5.0], {1.0: "A"}) is None


def test_only_f_variables_are_demographic():
    assert universe.is_demographic("F_PARTY_FINAL")
    assert not universe.is_demographic("ABRTMOR_W104")
    assert not universe.is_demographic(None)


def test_demographic_skip_is_off_by_default():
    base = {
        "exclude_waves": [],
        "max_substantive_options": 10,
        "min_substantive_options": 2,
        "ask_all_share": 0.98,
        "universe_purity": 0.99,
        "random_max_diff": 0.04,
        "exclude_prefixes": [],
    }
    assert items.ItemParams.from_dict(base).demographic_skip is False
    assert items.ItemParams.from_dict(base | {"demographic_skip": True}).demographic_skip is True
    assert universe.DEMOGRAPHIC_SKIP in universe.KEEP
