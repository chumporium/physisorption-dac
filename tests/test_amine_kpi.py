import numpy as np

from dacsys import amine_kpi as K


def test_minimum_energy_point():
    # Jajjawi et al. (2026): minimum specific energy 2.57 MWh/t (2.15 thermal + 0.42 electrical) near 10 C, 25 % RH
    h, e, p = K.kpi(10.0, 25.0)
    assert abs(h / (K.MWH_GJ * K.SCALE_HEAT) - 2.15) < 0.03
    assert abs(e / (K.MWH_GJ * K.SCALE_ELEC) - 0.43) < 0.03


def test_trends():
    h_dry, _, p_dry = K.kpi(20.0, 30.0)
    h_wet, _, p_wet = K.kpi(20.0, 90.0)
    assert h_wet > h_dry * 1.3            # water co-adsorption raises the heat demand
    _, _, p_hot = K.kpi(40.0, 15.0)
    assert p_hot < 0.5 < p_dry < p_wet    # hot, dry air lowers the productivity


def test_validity():
    v = K.valid(np.array([-20.0, 0.0, 45.0, 20.0]), np.array([60.0, 60.0, 6.0, 50.0]))
    assert v.tolist() == [False, True, False, True]
    assert K.valid(np.array([-20.0]), np.array([60.0]), idle_outside=False).all()
