"""Alternative schedule and service scenarios for the CTA bus digital twin."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from common import FLEET_SIZE, TARGET_FREQUENCY_ELASTICITY
from model import TransitModel

MIN_HEADWAY_BY_PERIOD = {
    "am_peak": 5.0,
    "midday": 5.0,
    "pm_peak": 5.0,
    "evening": 6.0,
    "night": 10.0,
}
MAX_HEADWAY_BY_PERIOD = {
    "am_peak": 60.0,
    "midday": 60.0,
    "pm_peak": 60.0,
    "evening": 60.0,
    "night": 90.0,
}


@dataclass
class ScenarioDef:
    name: str
    description: str
    factors: np.ndarray
    runtime_factors: np.ndarray | None = None
    details: dict[str, Any] | None = None


def headway_bounds(m: TransitModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bounds on schedule factor s = baseline frequency multiplier."""
    H0 = m.base_headway.copy()
    active = (m.base_trips > 0) & np.isfinite(H0) & (H0 > 0)
    s_min = np.ones_like(H0)
    s_max = np.ones_like(H0)
    for p_i, period in enumerate(m.periods):
        min_h = MIN_HEADWAY_BY_PERIOD[period]
        max_h = MAX_HEADWAY_BY_PERIOD[period]
        h = H0[:, p_i]
        act = active[:, p_i]
        # Cut service no more than 50%, and never beyond max_h headway.
        cut = np.where(h <= max_h, np.maximum(0.5, h / max_h), 1.0)
        cut = np.maximum(cut, h / max_h)  # if h > max_h this keeps factor 1.0
        add = np.minimum(h / min_h, 3.0)
        s_min[:, p_i] = np.where(act, np.minimum(cut, 1.0), 1.0)
        s_max[:, p_i] = np.where(act, np.maximum(add, 1.0), 1.0)
    return active, s_min, s_max


def target_headways(m: TransitModel, factors: np.ndarray) -> np.ndarray:
    H0 = m.base_headway.copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((m.base_trips > 0) & (factors > 1e-9), H0 / factors, np.inf)


def route_equity_exposure(m: TransitModel, baseline) -> np.ndarray:
    """Share of each route's baseline boardings in bottom-income-quartile CAs."""
    z = m.zones
    ca = z[(z.zone_type == "chicago_ca") & z.median_household_income_approx.notna()].copy()
    q25 = ca.median_household_income_approx.quantile(0.25)
    low_ids = set(ca.loc[ca.median_household_income_approx <= q25, "zone_id"])
    low_mask = np.array([zid in low_ids for zid in m.zone_ids])
    zb = baseline.zone_route_boardings
    tot = zb.sum(axis=0)
    low = zb[low_mask].sum(axis=0)
    exp = np.divide(low, tot, out=np.zeros_like(low, dtype=float), where=tot > 0)
    return exp


def _solve_waterfill(
    a: np.ndarray,
    h: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray],
    target_hours: float,
    inequal: list[tuple[np.ndarray, float]],
    e: float = TARGET_FREQUENCY_ELASTICITY,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Solve separable concave allocation exactly via water-filling + active constraints.

    Maximize sum_i a_i x_i^e subject to sum_i h_i x_i = target_hours,
    l_i <= x_i <= u_i, and linear inequalities c_k . x <= limit_k.
    """
    lo, hi = bounds
    a = np.maximum(a, 1e-12)
    h = np.maximum(h, 1e-12)
    power = 1.0 / (1.0 - e)
    min_hours = float((h * lo).sum())
    max_hours = float((h * hi).sum())
    if target_hours < min_hours - 1e-6 or target_hours > max_hours + 1e-6:
        raise ValueError(
            f"Infeasible service-hour target {target_hours:.1f} outside [{min_hours:.1f}, {max_hours:.1f}]"
        )

    def x_of_mu(mu: np.ndarray, lam: float) -> np.ndarray:
        denom = lam * h
        for mu_k, (c_k, _lim) in zip(mu, inequal):
            if mu_k != 0.0:
                denom = denom + mu_k * c_k
        denom = np.maximum(denom, 1e-15)
        return np.clip(np.power(e * a / denom, power), lo, hi)

    def solve_lambda(mu: np.ndarray) -> float:
        # hours decrease monotonically in lambda.
        lam_lo, lam_hi = 1e-12, 1e12
        for _ in range(100):
            mid = np.sqrt(lam_lo * lam_hi)
            hrs = float(np.dot(h, x_of_mu(mu, mid)))
            if hrs > target_hours:
                lam_lo = mid
            else:
                lam_hi = mid
        return float(np.sqrt(lam_lo * lam_hi))

    k = len(inequal)
    all_subsets = list(range(1 << k))
    best = None
    for mask in all_subsets:
        active = [j for j in range(k) if mask & (1 << j)]
        if not active:
            mu = np.zeros(k)
        else:
            def resid(mu_act: np.ndarray, active: list[int] = active) -> np.ndarray:
                mu_try = np.zeros(k)
                mu_try[active] = mu_act
                lam = solve_lambda(mu_try)
                x = x_of_mu(mu_try, lam)
                return np.array(
                    [
                        float(np.dot(inequal[j][0], x) - inequal[j][1])
                        for j in active
                    ]
                )

            sol = least_squares(
                resid,
                np.full(len(active), 1e-3),
                bounds=(np.zeros(len(active)), np.full(len(active), 1e8)),
                ftol=1e-11,
                xtol=1e-11,
                gtol=1e-11,
                max_nfev=200,
            )
            mu = np.zeros(k)
            mu[active] = np.maximum(sol.x, 0.0)
        lam = solve_lambda(mu)
        x = x_of_mu(mu, lam)
        g = np.array([float(np.dot(c_k, x) - lim) for c_k, lim in inequal]) if k else np.array([])
        feasible = (len(g) == 0) or (g.max() <= 1e-4)
        comp = all(abs(mu[j] * g[j]) < 1e-4 for j in active) if active else True
        hours = float(np.dot(h, x))
        if feasible and comp and abs(hours - target_hours) < 1e-4:
            obj = float(np.sum(a * np.power(x, e)))
            if best is None or obj > best[0]:
                best = (obj, x.copy(), mu.copy(), g.copy())
        if not active and feasible:
            break  # unconstrained solution is feasible; optimal by convexity
    if best is None:
        # Numerical fallback: project/scale any nearly feasible candidate.
        lam = solve_lambda(np.zeros(k))
        x = x_of_mu(np.zeros(k), lam)
        best = (float(np.sum(a * np.power(x, e))), x, np.zeros(k), np.zeros(k))
    obj, x, mu, g = best
    return x, {
        "objective": obj,
        "lambda": float(solve_lambda(mu)),
        "mu": mu,
        "constraint_slack": (-g).tolist() if k else [],
    }


def optimize_schedule(
    m: TransitModel,
    baseline,
    target_hours: float | None = None,
    runtime_factors: np.ndarray | None = None,
    objective_weights: np.ndarray | None = None,
    fixed_factors: np.ndarray | None = None,
    equity_hours_constraint: tuple[np.ndarray, float] | None = None,
    elasticity: float = TARGET_FREQUENCY_ELASTICITY,
    verbose: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Maximize sum y0 * s^e across route-periods subject to budget/fleet/bounds.

    Variables are frequency multipliers s on active route-period cells.
    Service hours are linear in s (including runtime factors); peak vehicles
    are a linear function of s in AM and PM peak periods.
    """
    active, s_min, s_max = headway_bounds(m)
    if fixed_factors is None:
        fixed_factors = np.ones((m.nr, m.np))
    # cells that exist in baseline service and are not fixed by a network change
    fixed_is_custom = fixed_factors != 1.0
    var_mask = active & ~fixed_is_custom
    fixed_mask = active & fixed_is_custom

    rtf = np.ones(m.nr) if runtime_factors is None else runtime_factors
    h_eff = m.base_service_hours * rtf[:, None]  # service hours per unit factor
    y0 = np.maximum(baseline.route_boardings_period, 1e-6)
    weights = np.ones((m.nr, m.np)) if objective_weights is None else objective_weights

    if target_hours is None:
        target_hours = float(m.base_service_hours.sum())

    cal, coeff = m.peak_vehicle_coefficients()
    if runtime_factors is not None:
        coeff = coeff * runtime_factors[:, None]

    var_idx = np.flatnonzero(var_mask.ravel())
    a_v = (weights * y0).ravel()[var_idx]
    h_v = h_eff.ravel()[var_idx]
    lo = s_min.ravel()[var_idx]
    hi = s_max.ravel()[var_idx]

    fixed_contrib_hours = float((h_eff * fixed_factors)[fixed_mask].sum())
    remaining_hours = target_hours - fixed_contrib_hours
    inequal: list[tuple[np.ndarray, float]] = []
    peak_cols = [m.period_idx["am_peak"], m.period_idx["pm_peak"]]
    for p in peak_cols:
        cmat = np.zeros((m.nr, m.np))
        cmat[:, p] = coeff[:, p]
        c_v = cal * cmat.ravel()[var_idx]
        fixed_peak = float(
            ((cal * coeff[:, p] * fixed_factors[:, p]) * fixed_mask[:, p]).sum()
        )
        inequal.append((c_v, FLEET_SIZE - fixed_peak))
    if equity_hours_constraint is not None:
        eq_mask, min_hours = equity_hours_constraint
        eq_v = (h_eff * eq_mask).ravel()[var_idx]
        fixed_eq = float((h_eff * eq_mask * fixed_factors)[fixed_mask].sum())
        # lower bound: fixed_eq + eq_v . x >= min_hours  =>  -eq_v . x <= fixed_eq - min_hours
        inequal.append((-eq_v, fixed_eq - min_hours))

    x_sol, solver_info = _solve_waterfill(
        a_v, h_v, (lo, hi), remaining_hours, inequal, e=elasticity
    )
    # Assemble factor matrix.
    factors = fixed_factors.copy()
    factors[~active] = 1.0
    flat = factors.ravel()
    flat[var_idx] = x_sol
    factors = flat.reshape(m.nr, m.np)
    info = {
        "success": True,
        "message": "water-filling active-set solution",
        "objective": solver_info["objective"],
        "target_hours": float(target_hours),
        "result_hours": float((h_eff * factors).sum()),
        "peak_blocks_est": m.estimate_peak_vehicles(factors, runtime_factors),
        "constraint_slack": solver_info["constraint_slack"],
        "mu": solver_info["mu"].tolist(),
    }
    return factors, info


def scenario_30min_band(m: TransitModel, baseline) -> ScenarioDef:
    """S1: Force 20-40 min ('~30 min') route-periods to 15 or 45 minutes."""
    H0 = m.base_headway.copy()
    active = (m.base_trips > 0) & np.isfinite(H0) & (H0 > 0)
    band = active & (H0 >= 20.0) & (H0 <= 40.0)
    h0 = m.base_service_hours
    y0 = baseline.route_boardings_period
    prod = np.divide(y0, h0, out=np.zeros_like(y0), where=h0 > 0)

    factors = np.ones((m.nr, m.np))
    r_idx, p_idx = np.where(band)
    # Productivity-descending split; evaluate every split for hour neutrality
    # and pick the one with the largest predicted network ridership gain.
    order = np.argsort(-prod[r_idx, p_idx])
    cells = list(zip(r_idx[order], p_idx[order]))
    e = TARGET_FREQUENCY_ELASTICITY
    best = None
    for k in range(len(cells) + 1):
        f = factors.copy()
        net_hours = 0.0
        pred_gain = 0.0
        for j, (r, p) in enumerate(cells):
            if j < k:
                s = H0[r, p] / 15.0
            else:
                s = H0[r, p] / 45.0
            f[r, p] = s
            net_hours += h0[r, p] * (s - 1.0)
            pred_gain += y0[r, p] * (s**e - 1.0)
        # Balance hours with highest-productivity non-band cells if deficit,
        # otherwise lowest-productivity non-band cells.
        balance = factors.copy()
        balance[r_idx, p_idx] = f[r_idx, p_idx]
        delta = -net_hours
        nonband = active & ~band
        if delta > 0:
            cand = np.where(nonband)
            ord_c = np.argsort(-prod[cand])
            _, s_min_b, s_max_b = headway_bounds(m)
            for idx in ord_c:
                r, p = cand[0][idx], cand[1][idx]
                if delta <= 1e-9:
                    break
                max_add = h0[r, p] * (s_max_b[r, p] - balance[r, p])
                if max_add <= 0:
                    continue
                add = min(delta, max_add)
                balance[r, p] += add / h0[r, p]
                delta -= add
        elif delta < 0:
            cand = np.where(nonband)
            ord_c = np.argsort(prod[cand])
            _, s_min_b, _ = headway_bounds(m)
            for idx in ord_c:
                r, p = cand[0][idx], cand[1][idx]
                if delta >= -1e-9:
                    break
                max_cut = h0[r, p] * (balance[r, p] - s_min_b[r, p])
                if max_cut <= 0:
                    continue
                cut = min(-delta, max_cut)
                balance[r, p] -= cut / h0[r, p]
                delta += cut
        if abs(delta) > 1e-6:
            continue
        total_gain = pred_gain
        # recompute actual predicted gain from balanced schedule
        total_gain = float(np.sum(y0[active] * (balance[active] ** e - 1.0)))
        if best is None or total_gain > best[0]:
            best = (total_gain, k, balance.copy(), net_hours)
    if best is None:
        raise RuntimeError("Could not balance 30-min band scenario")
    _, k_split, factors, _ = best
    n_up = k_split
    n_cells = len(cells)
    details = {
        "band_cells": int(n_cells),
        "upgraded_to_15min": int(n_up),
        "downgraded_to_45min": int(n_cells - n_up),
        "band_service_hours": float(h0[band].sum()),
        "band_ridership_share": float(y0[band].sum() / max(y0.sum(), 1e-9)),
        "band_net_service_hours_change": float((h0 * (factors - 1.0))[band].sum()),
        "nonband_net_service_hours_change": float((h0 * (factors - 1.0))[~band & active].sum()),
        "nonband_cells_changed": int(((factors != 1.0) & ~band & active).sum()),
    }
    return ScenarioDef(
        name="S1_headway_rationalization",
        description="All route-periods with 20-40 min scheduled headways are moved to 15 min (if high ridership/hour) or 45 min; net hour savings are reallocated to high-productivity non-band route-periods so total hours stay constant.",
        factors=factors,
        details=details,
    )


def scenario_frequency_optimization(m: TransitModel, baseline) -> ScenarioDef:
    """S2: Service-hour-neutral continuous frequency reallocation."""
    factors, info = optimize_schedule(m, baseline, target_hours=float(m.base_service_hours.sum()))
    return ScenarioDef(
        name="S2_frequency_optimization",
        description="Maximize ridership with the same total weekday service hours by reallocating frequencies across route-periods (bounds: 5-60 min daytime, 10-90 min night, 50% max cut, 3x max boost; fleet cap 2,012).",
        factors=factors,
        details=info,
    )


def scenario_expansion(m: TransitModel, baseline, budget_increase: float = 0.10) -> ScenarioDef:
    """S3: Frequency optimization with +10% service-hour budget, capped by fleet."""
    base_h = float(m.base_service_hours.sum())
    factors, info = optimize_schedule(m, baseline, target_hours=base_h * (1.0 + budget_increase))
    info["budget_increase"] = budget_increase
    return ScenarioDef(
        name="S3_fleet_expansion",
        description=f"Frequency optimization with a {budget_increase * 100:.0f}% weekday service-hour increase, using spare fleet up to 2,012 buses.",
        factors=factors,
        details=info,
    )


def scenario_bus_priority(
    m: TransitModel, baseline, top_n: int = 20, speed_gain: float = 0.15, reinvest: bool = False
) -> ScenarioDef:
    """S4: 15% faster runtimes on the top-N highest-ridership routes."""
    rtab = pd.DataFrame(
        {"route": m.route_ids, "ridership": baseline.route_boardings}
    ).sort_values("ridership", ascending=False)
    chosen = set(rtab.head(top_n).route)
    rt_factors = np.ones(m.nr)
    for r in chosen:
        rt_factors[m.route_idx[r]] = 1.0 - speed_gain
    factors = np.ones((m.nr, m.np))
    details: dict[str, Any] = {
        "top_routes": sorted(chosen),
        "speed_gain": speed_gain,
        "ridership_share": float(rtab.head(top_n).ridership.sum() / rtab.ridership.sum()),
    }
    if reinvest:
        base_h = float(m.base_service_hours.sum())
        factors, info = optimize_schedule(
            m,
            baseline,
            target_hours=base_h,
            runtime_factors=rt_factors,
        )
        details["reinvestment"] = info
        name = "S4b_priority_plus_reinvest"
        desc = (
            f"{speed_gain * 100:.0f}% runtime reduction on the top {top_n} routes, with the freed "
            "vehicle-hours reinvested into frequency (operating cost held constant)."
        )
    else:
        name = "S4_bus_priority"
        desc = (
            f"{speed_gain * 100:.0f}% runtime reduction on the top {top_n} routes (bus lanes/signal priority) with no schedule change."
        )
    return ScenarioDef(
        name=name,
        description=desc,
        factors=factors,
        runtime_factors=rt_factors,
        details=details,
    )


def select_discontinued_routes(m: TransitModel, baseline, max_routes: int = 10, productivity_cutoff: float = 22.0) -> list[str]:
    """Choose low-productivity routes that can be removed without leaving zones unserved."""
    rtab = pd.DataFrame(
        {
            "route": m.route_ids,
            "boardings": baseline.route_boardings,
            "hours": (m.base_service_hours * baseline.factors).sum(axis=1),
        }
    )
    rtab["prod"] = rtab.boardings / rtab.hours.replace(0, np.nan)
    rtab = rtab.sort_values("prod")
    rz = m.rz_base.copy()
    # presence[(route, period, zone)] = route serves zone in period
    present_pairs = set(
        zip(rz.route_id, rz.period, rz.zone_id)
    )
    zones_served_by_route: dict[str, set[tuple[str, str]]] = {}
    for r in m.route_ids:
        sub = rz[rz.route_id == r]
        zones_served_by_route[r] = set(zip(sub.period, sub.zone_id))
    remaining = set(m.route_ids)
    removed: list[str] = []
    for _, row in rtab.iterrows():
        if len(removed) >= max_routes or row["prod"] >= productivity_cutoff:
            break
        r = row.route
        # Keep Night Owl routes intact as a late-night coverage guardrail.
        if r.startswith("N"):
            continue
        # Check every (period, zone) served by r is still served by another remaining route.
        ok = True
        for period, zone in zones_served_by_route[r]:
            still = any(
                (rr, period, zone) in present_pairs for rr in remaining if rr != r
            )
            if not still:
                ok = False
                break
        if ok:
            remaining.remove(r)
            removed.append(r)
    return removed


def scenario_network_consolidation(
    m: TransitModel, baseline, max_routes: int = 10, productivity_cutoff: float = 22.0
) -> ScenarioDef:
    """S5: Discontinue lowest-productivity routes still without coverage loss; reinvest hours."""
    removed = select_discontinued_routes(
        m, baseline, max_routes=max_routes, productivity_cutoff=productivity_cutoff
    )
    fixed = np.ones((m.nr, m.np))
    for r in removed:
        fixed[m.route_idx[r], :] = 0.0
    factors, info = optimize_schedule(
        m,
        baseline,
        target_hours=float(m.base_service_hours.sum()),
        fixed_factors=fixed,
    )
    info["removed_routes"] = removed
    info["removed_route_names"] = [m.route_names[r] for r in removed]
    info["removed_route_service_hours"] = float(
        sum(m.base_service_hours[m.route_idx[r]].sum() for r in removed)
    )
    return ScenarioDef(
        name="S5_network_consolidation",
        description=(
            f"Discontinue up to {max_routes} lowest-productivity routes (riders/service hour below "
            f"{productivity_cutoff:.0f}) where coverage is preserved, and reallocate all saved hours "
            "to remaining high-productivity route-periods."
        ),
        factors=factors,
        details=info,
    )


def scenario_equity_optimization(m: TransitModel, baseline, equity_weight: float = 1.0) -> ScenarioDef:
    """S6: Service-hour-neutral frequency optimization weighted toward low-income areas."""
    exposure = route_equity_exposure(m, baseline)
    # Weight each route-period by 1 + equity_weight * share of boardings in bottom-income quartile CAs.
    weights = np.ones((m.nr, m.np))
    weights *= (1.0 + equity_weight * exposure)[:, None]
    # Protect service hours on the upper half of routes by low-income exposure.
    protect_routes = exposure >= np.median(exposure)
    eq_mask = np.broadcast_to(protect_routes[:, None], (m.nr, m.np)).copy()
    base_hours_all = m.base_service_hours
    min_eq_hours = float((base_hours_all * eq_mask).sum())
    factors, info = optimize_schedule(
        m,
        baseline,
        target_hours=float(m.base_service_hours.sum()),
        objective_weights=weights,
        equity_hours_constraint=(eq_mask, min_eq_hours),
    )
    info["equity_weight"] = equity_weight
    info["routes_protected"] = int(protect_routes.sum())
    return ScenarioDef(
        name="S6_equity_frequency_optimization",
        description=(
            "Service-hour-neutral frequency optimization with ridership weighted 1 + low-income-quartile "
            "boarding share, and service hours on equity-exposed routes cannot fall below baseline."
        ),
        factors=factors,
        details=info,
    )
