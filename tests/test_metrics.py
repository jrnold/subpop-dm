import numpy as np

from subpopdm import metrics

POS = np.array([1.0, 2.0, 3.0])


def test_perfect_prediction():
    p = np.array([0.2, 0.5, 0.3])
    assert metrics.brier(p, p) == 0
    assert metrics.rps(p, p, POS) == 0
    assert np.isclose(metrics.cross_entropy(p, p, 0.0), -(p * np.log(p)).sum())
    assert np.isclose(
        metrics.cross_entropy(p, p, 0.0) - metrics.kl(p, p, 0.0), -(p * np.log(p)).sum()
    )


def test_rps_uses_order():
    obs = np.array([1.0, 0.0, 0.0])
    near = np.array([0.0, 1.0, 0.0])
    far = np.array([0.0, 0.0, 1.0])
    assert np.isclose(metrics.brier(obs, near), metrics.brier(obs, far))
    assert metrics.rps(obs, far, POS) > metrics.rps(obs, near, POS)
    assert np.isclose(metrics.rps(obs, far, POS), 1.0)
    assert np.isclose(metrics.rps(obs, near, POS), 0.5)


def test_rign_known_value_and_order():
    obs = np.array([0.5, 0.5, 0.0])
    pred = np.array([0.25, 0.25, 0.5])
    g, f = np.array([0.5, 1.0]), np.array([0.25, 0.5])
    want = -(g * np.log(f) + (1 - g) * np.log(1 - f)).mean()
    assert np.isclose(metrics.rign(obs, pred, POS, 1e-9), want)
    far = np.array([0.0, 0.0, 1.0])
    near = np.array([0.0, 1.0, 0.0])
    o = np.array([1.0, 0.0, 0.0])
    assert metrics.rign(o, far, POS, 1e-4) > metrics.rign(o, near, POS, 1e-4)


def test_off_scale_option_dropped_and_vectorized():
    pos = np.array([1.0, 2.0, np.nan, 3.0])
    p = np.array([[0.2, 0.3, 0.1, 0.4], [0.2, 0.3, 0.1, 0.4]])
    q = np.array([[0.2, 0.3, 0.5, 0.4], [0.2, 0.3, 0.1, 0.4]])
    r = metrics.rps(p, q, pos)
    assert r.shape == (2,)
    assert r[1] == 0
    assert r[0] < 1e-12
    assert np.isnan(metrics.rps(p[0], q[0], np.array([1.0, np.nan, np.nan, np.nan])))
