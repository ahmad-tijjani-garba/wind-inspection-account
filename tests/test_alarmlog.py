import numpy as np
from experiments.alarmlog import pauses, through
def test_pauses():
    p = np.r_[np.full(10, 500.), np.full(145, 0.), np.full(5, 500.), np.full(144, np.nan), 500.]
    assert pauses(p) == [(10, 155)]
def test_through():
    assert through(0, 100, 50, 80, 3) == (True, True) and through(0, 60, 50, 80, 3) == (True, False)
    assert through(51, 100, 50, 80, 3) == (False, True) and through(60, 100, 50, 80, 3) is None and through(0, 40, 50, 80, 3) is None
