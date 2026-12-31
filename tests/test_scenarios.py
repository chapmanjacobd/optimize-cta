from __future__ import annotations

import numpy as np
import pytest

from model import TransitModel
from scenarios import _solve_waterfill, headway_bounds, target_headways


def test_waterfill_equal_cells_split_hours_equally() -> None:
    # Two identical cells, linear budget: symmetric optimum splits 3 hours 1.5/1.5.
    a = np.array([1.0, 1.0])
    h = np.array([1.0, 1.0])
    lo = np.array([0.5, 0.5])
    hi = np.array([2.0, 2.0])
    x, info = _solve_waterfill(a, h, (lo, hi), target_hours=3.0, inequal=[], e=0.5)
    assert np.allclose(x, [1.5, 1.5], atol=1e-6)
    assert np.isclose(np.dot(h, x), 3.0, atol=1e-6)
    assert all(lo <= x) and all(x <= hi)


def test_waterfill_respects_bounds() -> None:
    # Target near lower bound pushes the low-value cell to its lower bound.
    a = np.array([10.0, 1.0])
    h = np.array([1.0, 1.0])
    lo = np.array([0.5, 0.5])
    hi = np.array([2.0, 2.0])
    x, _ = _solve_waterfill(a, h, (lo, hi), target_hours=1.5, inequal=[], e=0.5)
    assert np.isclose(np.dot(h, x), 1.5, atol=1e-6)
    assert np.allclose(x, [1.0, 0.5], atol=1e-5)


def test_waterfill_respects_linear_constraint() -> None:
    # Equal cells, x1 capped at 1 via constraint, total 2.5 -> x=[1, 1.5].
    a = np.array([1.0, 1.0])
    h = np.array([1.0, 1.0])
    lo = np.array([0.0, 0.0])
    hi = np.array([2.0, 2.0])
    inequal = [(np.array([1.0, 0.0]), 1.0)]
    x, info = _solve_waterfill(a, h, (lo, hi), target_hours=2.5, inequal=inequal, e=0.5)
    assert np.allclose(x, [1.0, 1.5], atol=1e-5)
    assert np.isclose(np.dot(h, x), 2.5, atol=1e-6)
    assert info["constraint_slack"][0] >= -1e-6


def test_waterfill_infeasible_budget_raises() -> None:
    a = np.array([1.0])
    h = np.array([2.0])
    with pytest.raises(ValueError):
        _solve_waterfill(a, h, (np.array([0.5]), np.array([1.0])), 10.0, [], e=0.5)


def test_headway_bounds_contain_baseline_and_invert(model: TransitModel) -> None:
    active, s_min, s_max = headway_bounds(model)
    assert (s_min[active] <= 1.0 + 1e-9).all()
    assert (s_max[active] >= 1.0 - 1e-9).all()
    assert (s_min[active] > 0).all()
    ones = np.ones((model.nr, model.np))
    h = target_headways(model, ones)
    finite = active & np.isfinite(model.base_headway)
    assert np.allclose(h[finite], model.base_headway[finite])
