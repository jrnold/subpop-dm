from subpopdm import text

VOCAB = {"your": "your", "not": "not", "men": "men", "republican": "Republican"}


def test_stem_then_item():
    p = text.parse_label(
        "PRIPRES_RA_W120",
        "PRIPRES_RA_W120. How much of a priority should each of the following be ...?    "
        "Addressing issues around race",
    )
    assert p.stem.startswith("How much")
    assert p.item == "Addressing issues around race"
    assert text.clean_text(p, VOCAB) == (
        "How much of a priority should each of the following be? Addressing issues around race"
    )


def test_item_first_format():
    p = text.parse_label(
        "ENV2_a_W169", "ENV2_a_W169. More offshore drilling // Do you favor or oppose expanding"
    )
    assert p.item == "More offshore drilling"
    assert text.clean_text(p, VOCAB) == "Do you favor or oppose expanding: More offshore drilling"


def test_caps_emphasis_lowered_but_acronyms_kept():
    p = text.parse_label("Q_W1", "Q_W1. Do YOUR views on NATO matter, or NOT [at all]...")
    assert text.clean_text(p, VOCAB) == "Do your views on NATO matter, or not at all"


def test_piped_and_truncated_flags():
    assert text.parse_label("Q_W1", "Q_W1. Earlier, you said you attend").piped
    assert text.parse_label("Q_W1", "Q_W1. " + "x" * 260).truncated


def test_proper_noun_keeps_capital():
    p = text.parse_label("Q_W1", "Q_W1. Do you think the REPUBLICAN Party is united")
    assert text.clean_text(p, VOCAB) == "Do you think the Republican Party is united"


def test_possessive_in_caps():
    vocab = {"trump": "Trump", "biden": "Biden"}
    p = text.parse_label("Q_W1", "Q_W1. Rate TRUMP’S and BIDEN'S records")
    assert text.clean_text(p, vocab) == "Rate Trump’s and Biden's records"


def test_case_vocabulary():
    vocab = text.case_vocabulary(
        [
            "Is your view, your vote",
            "Do the Republican and the Republican",
            "Do the republican",
            "Not now. Not ever, nato once",
        ]
    )
    assert vocab["your"] == "your"
    assert vocab["republican"] == "Republican"
    assert "not" not in vocab  # only ever sentence-initial
    assert "nato" not in vocab  # seen once
