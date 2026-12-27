import numpy as np, pandas as pd
from experiments import care_checks as cc
def test_same_visits():
    m, p = cc.same_visits(1., [10] * 5, 5, n=2000); assert m < .8 and p < .1
    assert cc.same_visits(.2, [10] * 5, 1, n=500)[1] == 1
def test_within_turbine_ignores_turbine_effects():
    d = pd.DataFrame(dict(score=np.r_[np.ones(6), np.zeros(6)], fault=np.r_[np.ones(6, bool), np.zeros(6, bool)], asset=np.repeat([0, 1], 6))); assert cc.within(d, n=200)[0] == 1
