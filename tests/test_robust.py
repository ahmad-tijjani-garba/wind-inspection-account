import numpy as np, pytest
from experiments.robust import shape, met, LD14, LD
from experiments.prep_penmanshiel import turbine

def test_shapes_start_end_and_size():
    g = np.random.default_rng(0)
    r, s, l, i = (shape(k, 1.5, g) for k in ("ramp", "step", "late", "intermittent"))
    assert all(len(x) == LD14 for x in (r, s, l, i)); assert np.isclose(r[0], 1) and np.isclose(r[-1], 1.5) and np.allclose(s, 1.5)
    assert np.allclose(l[:9 * 144], 1) and np.isclose(l[-1], 1.5); d = i.reshape(LD, 144); assert (d == d[:, :1]).all() and {round(float(x), 3) for x in d[:, 0]} <= {1.0, 1.5}

def test_met_excess_is_largest_over_any_window():
    k = np.zeros((2, 140), int); k[0, 100:104] = 1; sv = np.ones((2, 140), bool); m = met(k, sv, 0, 20, [(0, 99 * 144, 113 * 144), (1, 0, 14 * 144)])
    assert np.isclose(m["excess"], 4 - 4 * 1 / 30.4375) and m["recall"] == .5 and m["inspections"] == 4

def test_turbine_index_skips_wt03():
    assert [turbine(f"x/Turbine_Data_Penmanshiel_{w:02d}_2020-01-01_-_2021-01-01_1.csv") for w in (1, 2, 4, 15)] == [0, 1, 2, 13]
    with pytest.raises(ValueError): turbine("Turbine_Data_Penmanshiel_03_x.csv")
