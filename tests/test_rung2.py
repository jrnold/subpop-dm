import numpy as np
import pandas as pd
import torch

from subpopdm import features, rung2
from subpopdm.groups import OVERALL


def test_group_text() -> None:
    assert features.group_text(OVERALL) == "All U.S. adults"
    assert (
        features.group_text("POLPARTY=Democrat&AGE=18-29")
        == "Political party: Democrat; Age: 18-29"
    )


def _setup(topline: bool):
    cells = pd.DataFrame(
        {
            "survey": ["ATP"] * 3,
            "wave": [1] * 3,
            "qkey": ["Q", "Q", "R"],
            "group_id": [OVERALL, "SEX=Male", OVERALL],
            "option_labels": [["Yes", "No", "Refused"]] * 2 + [["A", "B", "C"]],
            "option_kinds": [["substantive", "substantive", "refused"]] * 2 + [["substantive"] * 3],
            "p": [np.array([0.7, 0.3]), np.array([0.6, 0.4]), np.array([0.2, 0.3, 0.5])],
        }
    )
    qi = {("ATP", 1, "Q"): 0, ("ATP", 1, "R"): 1}
    oi = {"yes": 0, "no": 1, "a": 2, "b": 3, "c": 4}
    gi = {OVERALL: 0, "SEX=Male": 1}
    t = rung2.build_tensors(cells, qi, oi, gi, eps=0.01)
    torch.manual_seed(0)
    model = rung2.ShareHead(
        torch.randn(2, 8), torch.randn(5, 8), torch.randn(2, 8), 4, 8, 0.0, topline=topline
    )
    return cells, t, model


def test_tensors_pad_and_mask() -> None:
    _, t, _ = _setup(topline=False)
    assert t.mask.sum(dim=1).tolist() == [2, 2, 3]
    assert t.option[0, :2].tolist() == [0, 1]
    assert torch.allclose(t.target[1, :2], torch.tensor([0.6, 0.4]))
    # Each cell's topline is its item's Overall shares.
    assert torch.allclose(t.log_top[1, :2], torch.log(torch.tensor([0.71, 0.31])))


def test_predictions_are_distributions_over_real_options() -> None:
    for topline in (False, True):
        _, t, model = _setup(topline)
        preds = rung2.predict(model, t, size=2, device="cpu")
        assert [len(p) for p in preds] == [2, 2, 3]
        assert all(np.isclose(p.sum(), 1.0) for p in preds)


def test_topline_variant_starts_near_the_topline() -> None:
    _, t, model = _setup(topline=True)
    with torch.no_grad():
        for layer in model.mlp:
            if isinstance(layer, torch.nn.Linear):
                layer.weight.zero_()
                layer.bias.zero_()
    pred = rung2.predict(model, t, size=4, device="cpu")
    expected = np.array([0.71, 0.31]) / 1.02
    assert np.allclose(pred[1], expected, atol=1e-6)


def test_options_are_unordered() -> None:
    """Reordering an item's options reorders its predictions and changes nothing else."""
    _, t, model = _setup(topline=False)
    model.eval()
    perm = torch.tensor([2, 0, 1])
    option = t.option.clone()
    option[2, :3] = t.option[2, perm]
    with torch.no_grad():
        a = model(t.item, t.group, t.option, t.mask, t.log_top)[2, :3]
        b = model(t.item, t.group, option, t.mask, t.log_top)[2, :3]
    assert torch.allclose(a[perm], b, atol=1e-6)
