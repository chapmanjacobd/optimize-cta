from __future__ import annotations

import numpy as np

from model import TransitModel


def test_period_od_matrices_sum_to_one(model: TransitModel) -> None:
    for mat in model.period_od_raw:
        assert np.isclose(mat.sum(), 1.0, atol=1e-9)
        assert (mat >= 0).all()


def test_nonwork_gravity_matches_spatial_margins(model: TransitModel) -> None:
    # The non-work component is doubly constrained to boardings and the
    # smoothed (boardings+alightings)/2 attraction. Check row margin (exactly
    # constrained) and column margin (constrained to attraction, not boardings).
    mat = model.od_nonwork
    assert np.allclose(mat.sum(axis=1), model.zone_boardings_target_share, atol=1e-5)
    # Symmetric mixture attraction used in _load_od: 0.5*(tb+ta).
    expected_attraction = 0.5 * (
        model.zone_boardings_target_share + model.zone_alightings_target_share
    )
    assert np.allclose(mat.sum(axis=0), expected_attraction, atol=1e-5)


def test_demand_multiplier_power_law_and_cap() -> None:
    c_base = np.array([[10.0, 10.0]])
    c_new = np.array([[20.0, np.inf]])
    beta = 2.0
    mult = TransitModel.demand_multiplier(c_new, c_base, beta, expense_cap=(0.5, 2.0))
    # Double generalized cost -> 2^-2 = 0.25; unreachable -> 0.
    assert np.allclose(mult[0, 0], 0.25)
    assert mult[0, 1] == 0.0
    # Ratio beyond cap is clipped to 2.0 before applying the exponent.
    c_extreme = np.array([[100.0, 10.0]])
    mult2 = TransitModel.demand_multiplier(c_extreme, c_base, beta, expense_cap=(0.5, 2.0))
    assert np.isclose(mult2[0, 0], 0.25)
    assert np.isclose(mult2[0, 1], 1.0)


def test_baseline_peak_vehicles_recover_gtfs_peak_blocks(model: TransitModel) -> None:
    factors = np.ones((model.nr, model.np))
    assert np.isclose(model.estimate_peak_vehicles(factors), 1627.0, rtol=1e-6)
    assert np.isclose(model.estimate_peak_vehicles(factors), model.gtfs_peak_blocks, rtol=1e-6)
    # The underlying cycle-time formula is linear in frequency factors.
    assert np.isclose(model.estimate_peak_vehicles(factors * 1.5), 1627.0 * 1.5, rtol=1e-6)


def test_runtime_factor_reduces_peak_vehicles(model: TransitModel) -> None:
    factors = np.ones((model.nr, model.np))
    rt = np.ones(model.nr)
    rt[:] = 0.85
    assert np.isclose(model.estimate_peak_vehicles(factors, rt), 1627.0 * 0.85, rtol=1e-6)
