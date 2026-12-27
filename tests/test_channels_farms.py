import numpy as np
from alarmbudget.detectors import make
from experiments.channels_farms import residuals, warm, top3

def test_ramp_shortcut_equals_rescoring():
    g = np.random.default_rng(0); D = g.normal(size=(6000, 3)); X = np.c_[D, D @ g.normal(size=(3, 4)) + .3 * g.normal(size=(6000, 4))].astype("float32"); m = make("lgbm").fit(X[:4000], 3); Z = X[4000:4288].copy(); R = residuals(m, Z).T; c, f, sg = 2, 6., 2.5
    Y = Z.copy(); Y[:, 3 + c] += (f * np.linspace(0, 1, 288) / sg).astype("float32"); N = residuals(m, Y).T; assert np.allclose(warm(R[c], f, sg, m.sd[c]), N[c], atol=1e-4)
    keep = [j for j in range(4) if j != c]; assert np.array_equal(N[keep], R[keep]); assert np.allclose(top3(N.T), m.score(Y), atol=1e-5)
