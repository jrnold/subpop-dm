"""Training curves: parsing the logs and the topline prompts, and the reference scores."""

import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import training_curves as tc


def _eval(step, ce):
    overall = {"soft_nll": ce, "accuracy": 0.5}
    return json.dumps(
        {"event": "eval", "step": step, "sets": {"dev": {"raw": {"overall": overall}}}}
    )


def _record(target, shares):
    text = ", ".join(f"{k} {v:.1f}%" for k, v in shares.items())
    answer = {"instructions": f"How much? \n\n{tc.LEAD}{text}."}
    return {"questions": {"answer": answer}, "targets": {"answer": target}}


def test_curve_sorts_steps_and_keeps_the_last_repeat():
    log = [
        _eval(377, 1.1),
        json.dumps({"event": "train", "step": 1}),
        _eval(0, 1.3),
        _eval(377, 1.0),
    ]
    assert tc.curve(log) == [(0, 1.3, 0.5), (377, 1.0, 0.5)]


def test_topline_is_matched_by_label_not_position():
    r = _record({"No": 0.2, "Yes, a lot": 0.8}, {"Yes, a lot": 70.0, "No": 30.0})
    text = r["questions"]["answer"]["instructions"]
    assert tc.prompt_topline(text, ["No", "Yes, a lot"]) == [0.3, 0.7]
    with pytest.raises(ValueError, match="no share"):
        tc.prompt_topline(text, ["Maybe"])


def test_references():
    r = _record({"A": 0.5, "B": 0.5}, {"A": 50.0, "B": 50.0})
    ref = tc.references([r])
    assert all(math.isclose(v, math.log(2)) for v in ref.values())
