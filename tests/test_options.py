import math

import pytest

from subpopdm import options


@pytest.mark.parametrize(
    ("code", "label", "kind"),
    [
        (99.0, "Refused", options.REFUSED),
        (99.0, "Don't know/Refused/Web blank", options.REFUSED),
        (3.0, "Not sure", options.DK),
        (98.0, "Don't know", options.DK),
        (98.0, "Other", options.SUBSTANTIVE),
        (3.0, "No opinion either way", options.SUBSTANTIVE),
        (98.0, "Not applicable", options.NOT_APPLICABLE),
    ],
)
def test_option_kind(code, label, kind):
    assert options.option_kind(code, label) == kind


def test_two_options_are_ordered_and_unlisted_lists_are_not():
    kinds = [options.SUBSTANTIVE, options.SUBSTANTIVE, options.REFUSED]
    ok, pos = options.ordinal_positions(["Favor", "Oppose", "Refused"], kinds)
    assert ok
    assert pos[:2] == [1.0, 2.0]
    assert math.isnan(pos[2])
    ok, _ = options.ordinal_positions(["Zzz", "Yyy", "Xxx"], [options.SUBSTANTIVE] * 3)
    assert not ok


def test_coded_lists_follow_ordinal_sets():
    kinds = [options.SUBSTANTIVE] * 3
    ok, pos = options.ordinal_positions(["Better", "Worse", "About the same"], kinds)
    assert ok
    assert pos == [1.0, 3.0, 2.0]
    ok, _ = options.ordinal_positions(["The U.S.", "China", "Russia"], kinds)
    assert not ok


def test_ordinal_sets_are_well_formed():
    for key, pos in options.ordinal_sets().items():
        n = len(key.split("|"))
        if pos is not None:
            assert len(pos) == n, key
            on = [p for p in pos if p is not None]
            assert len(on) >= 2, key
            assert len(set(on)) == len(on), key
