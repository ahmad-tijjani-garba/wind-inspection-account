import numpy as np, pytest
from alarmbudget.detectors import make, DETECTORS
@pytest.mark.parametrize("d", ["iforest", "lgbm", "convae", "maskedae"])
def test_seed_changes_training_and_is_repeatable(d):
    X = np.random.default_rng(5).normal(size=(3000, 6)).astype("float32"); X[:, 4] += X[:, 0]
    s = {n: make(n).fit(X, 2).score(X[:200]) for n in (d, d + "_s1")}
    assert np.allclose(make(d).fit(X, 2).score(X[:200]), s[d], atol=1e-4) and not np.allclose(s[d], s[d + "_s1"], atol=1e-3)
