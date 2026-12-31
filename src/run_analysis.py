#!/usr/bin/env python3
"""Run calibration, validation, scenarios, figures, and Markdown report.

Usage: uv run python src/run_analysis.py
"""

from __future__ import annotations

import json
import pickle
import time
from itertools import pairwise
from typing import Any

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import scenarios as sc
from common import (
    CTA_FACTS_2026,
    EXPECTED_UNLINKED_TRIP_MILES,
    FIGURES,
    FLEET_SIZE,
    NTD_2025_BUS,
    OUTPUTS,
    PROCESSED,
    RAW,
    TARGET_FREQUENCY_ELASTICITY,
    TRANSFER_PENALTY_MIN,
)
from model import SimResult, TransitModel

NTD_UPT = float(NTD_2025_BUS["unlinked_passenger_trips"])
NTD_VRH = float(NTD_2025_BUS["vehicle_revenue_hours"])
NTD_COST_VRH = float(NTD_2025_BUS["cost_per_vrh_usd"])
NTD_OPEX = float(NTD_2025_BUS["operating_expense_usd"])
BASELINE_ANNUAL_COST = NTD_VRH * NTD_COST_VRH


def build_income_quartiles(m: TransitModel) -> pd.Series:
    ca = m.zones[(m.zones.zone_type == "chicago_ca") & m.zones.median_household_income_approx.notna()].copy()
    ca["income_quartile"] = pd.qcut(
        ca.median_household_income_approx, 4, labels=["Q1", "Q2", "Q3", "Q4"]
    )
    return ca.set_index("zone_id")["income_quartile"]


def zone_service_hours(m: TransitModel, res: SimResult, runtime_factors: np.ndarray | None = None) -> np.ndarray:
    rtf = np.ones(m.nr) if runtime_factors is None else runtime_factors
    route_hours = (m.base_service_hours * res.factors * rtf[:, None]).sum(axis=1)
    zb = res.zone_route_boardings
    tot = res.route_boardings
    share = np.divide(zb, tot[None, :], out=np.zeros_like(zb), where=tot[None, :] > 0)
    return share @ route_hours


def extended_metrics(m: TransitModel, res: SimResult, name: str, description: str = "") -> dict[str, Any]:
    met = dict(res.metrics)
    base_boardings = m._baseline_boardings
    base_hours = m._baseline_hours
    board_ratio = met["boardings"] / base_boardings
    hours_ratio = met["service_hours"] / base_hours
    annual_riders = NTD_UPT * board_ratio
    annual_hours = NTD_VRH * hours_ratio
    annual_cost = annual_hours * NTD_COST_VRH
    out = {
        "scenario": name,
        "description": description,
        "boardings": met["boardings"],
        "boardings_change_pct": (board_ratio - 1) * 100,
        "linked_trips": met["linked_trips"],
        "service_hours": met["service_hours"],
        "service_hours_change_pct": (hours_ratio - 1) * 100,
        "service_hours_peak": met["service_hours_peak"],
        "peak_blocks_est": met["peak_blocks_est"],
        "fleet_spare": met["fleet_spare"],
        "fleet_utilization_pct": met["peak_blocks_est"] / FLEET_SIZE * 100,
        "avg_ivt_min": met["avg_ivt_min"],
        "avg_wait_min": met["avg_wait_min"],
        "avg_walk_transfer_min": met["avg_walk_transfer_min"],
        "avg_journey_min": met["avg_journey_min"],
        "boardings_per_trip": met["boardings_per_trip"],
        "transfer_rate": met["transfer_rate"],
        "avg_trip_miles": met["avg_trip_miles"],
        "mean_load_factor": met["mean_load_factor"],
        "max_route_load_factor": met["max_route_load_factor"],
        "annual_ridership": annual_riders,
        "annual_ridership_change": annual_riders - NTD_UPT,
        "annual_service_hours": annual_hours,
        "annual_operating_cost_usd": annual_cost,
        "annual_operating_cost_change_usd": annual_cost - BASELINE_ANNUAL_COST,
        "cost_per_rider_usd": annual_cost / annual_riders,
        "incremental_cost_per_added_rider_usd": (
            (annual_cost - BASELINE_ANNUAL_COST) / (annual_riders - NTD_UPT)
            if abs(annual_riders - NTD_UPT) > 1
            else np.nan
        ),
    }
    return out


def equity_metrics(
    m: TransitModel,
    quartile_lookup: pd.Series,
    baseline_res: SimResult,
    baseline_hours_zone: np.ndarray,
    res: SimResult,
    runtime_factors: np.ndarray | None = None,
) -> tuple[dict, pd.DataFrame]:
    hours_zone = zone_service_hours(m, res, runtime_factors)
    df = pd.DataFrame(
        {
            "zone_id": m.zone_ids,
            "quartile": quartile_lookup.reindex(m.zone_ids).values,
            "population": m.zones.total_population.values,
            "median_household_income_approx": m.zones.median_household_income_approx.values,
            "boardings": res.zone_boardings,
            "base_boardings": baseline_res.zone_boardings,
            "service_hours": hours_zone,
            "base_service_hours": baseline_hours_zone,
        }
    )
    ca = df[df.quartile.notna()].copy()
    grp = (
        ca.groupby("quartile", observed=True)
        .agg(
            population=("population", "sum"),
            boardings=("boardings", "sum"),
            base_boardings=("base_boardings", "sum"),
            service_hours=("service_hours", "sum"),
            base_service_hours=("base_service_hours", "sum"),
        )
        .reset_index()
    )
    grp["boardings_per_capita"] = grp.boardings / grp.population
    grp["base_boardings_per_capita"] = grp.base_boardings / grp.population
    grp["service_hours_per_capita"] = grp.service_hours / grp.population
    grp["base_service_hours_per_capita"] = grp.base_service_hours / grp.population
    grp["ridership_change_pct"] = (grp.boardings / grp.base_boardings - 1) * 100
    grp["service_hours_change_pct"] = (grp.service_hours / grp.base_service_hours - 1) * 100
    total_board = grp.boardings.sum()
    base_total_board = grp.base_boardings.sum()
    grp["ridership_share"] = grp.boardings / total_board * 100
    grp["base_ridership_share"] = grp.base_boardings / base_total_board * 100
    q1 = grp[grp.quartile == "Q1"].iloc[0]
    q4 = grp[grp.quartile == "Q4"].iloc[0]
    metrics = {
        "q1_ridership_change_pct": float(q1.ridership_change_pct),
        "q4_ridership_change_pct": float(q4.ridership_change_pct),
        "q1_service_hours_change_pct": float(q1.service_hours_change_pct),
        "q4_service_hours_change_pct": float(q4.service_hours_change_pct),
        "q1_ridership_share_pct": float(q1.ridership_share),
        "q1_base_ridership_share_pct": float(q1.base_ridership_share),
        "q1_ridership_share_change_pp": float(q1.ridership_share - q1.base_ridership_share),
    }
    return metrics, df


def make_figures(
    m: TransitModel,
    baseline_res: SimResult,
    route_df: pd.DataFrame,
    scenario_defs: list[sc.ScenarioDef],
    results: dict[str, SimResult],
    metrics_df: pd.DataFrame,
    equity_dfs: dict[str, pd.DataFrame],
    validation: dict,
    calib: dict,
) -> dict[str, str]:
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.alpha": 0.25})
    paths = {}

    # ---- Figure 1: baseline service & productivity ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    ax = axes[0]
    sh = route_df.service_hours.values
    rid = route_df.observed_avg_weekday.values
    prod = route_df.riders_per_service_hour.values
    sca = ax.scatter(sh, rid, c=prod, s=28, cmap="viridis", alpha=0.85, edgecolor="none")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Weekday vehicle-hours per route (log)")
    ax.set_ylabel("Average weekday boardings (log)")
    ax.set_title("Baseline route supply vs demand")
    cb = fig.colorbar(sca, ax=ax)
    cb.set_label("Riders per vehicle-hour")
    for _, row in route_df.head(10).iterrows():
        ax.annotate(str(row.route), (row.service_hours, row.observed_avg_weekday), fontsize=7, xytext=(3, 2), textcoords="offset points")
    ax = axes[1]
    H = m.base_headway
    SH = m.base_service_hours
    bins = [0, 8, 10, 12, 15, 20, 30, 45, 60, 10000]
    labels = ["<8", "8-10", "10-12", "12-15", "15-20", "20-30", "30-45", "45-60", "60+"]
    hours_by_bin = []
    for lo, hi in pairwise(bins):
        mask = (H >= lo) & (H < hi) & (SH > 0)
        hours_by_bin.append(SH[mask].sum())
    bars = ax.bar(labels, hours_by_bin, color="#4c72b0")
    ax.set_xlabel("Characteristic scheduled headway (minutes, route-period)")
    ax.set_ylabel("Weekday vehicle-hours")
    ax.set_title("Where scheduled service hours sit by frequency")
    ax.tick_params(axis="x", rotation=30)
    total_sh = sum(hours_by_bin)
    for b, v in zip(bars, hours_by_bin):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v/total_sh*100:.0f}%", ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    p = FIGURES / "fig1_service_baseline.png"
    fig.savefig(p)
    plt.close(fig)
    paths["fig1"] = str(p.relative_to(OUTPUTS))

    # ---- Figure 2: validation & spatial ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    ax = axes[0]
    ax.scatter(route_df.observed_avg_weekday, route_df.sim_boardings, s=20, alpha=0.8, color="#2a6f97")
    lims = [50, max(route_df.sim_boardings.max(), route_df.observed_avg_weekday.max()) * 1.2]
    ax.plot(lims, lims, color="black", lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Observed trailing-12m weekday boardings")
    ax.set_ylabel("Simulated baseline boardings")
    ax.set_title(f"Route fit: r={validation['route_corr']:.3f}, wMAPE={validation['route_wmape_pct']:.1f}%")
    ax = axes[1]
    zb = baseline_res.zone_boardings
    zt = m.zone_boardings_target_share * m.targets.sum()
    ax.scatter(zt, zb, s=18, alpha=0.8, color="#bc4749")
    mlim = [1, max(zt.max(), zb.max()) * 1.2]
    ax.plot(mlim, mlim, color="black", lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("2012 stop-usage-implied 2026 zone boardings")
    ax.set_ylabel("Simulated baseline zone boardings")
    ax.set_title(f"Zone fit: r={validation['zone_corr_target']:.3f}")
    ax = axes[2]
    ca = gpd.read_file(RAW / "community_areas.geojson").to_crs(4326)
    ca["zone_id"] = "CA_" + ca.community.str.upper().str.strip()
    zdf = pd.DataFrame(
        {
            "zone_id": m.zone_ids,
            "boardings": baseline_res.zone_boardings,
            "population": m.zones.total_population.values,
        }
    )
    zdf["boardings_per_capita"] = zdf.boardings / zdf.population
    ca = ca.merge(zdf, on="zone_id", how="left")
    ca.plot(
        column="boardings_per_capita",
        ax=ax,
        cmap="magma_r",
        legend=True,
        legend_kwds={"label": "Weekday boardings per resident", "shrink": 0.8},
        edgecolor="white",
        linewidth=0.3,
    )
    ax.set_axis_off()
    ax.set_title("Baseline bus boardings per resident (Chicago)")
    fig.tight_layout()
    p = FIGURES / "fig2_validation.png"
    fig.savefig(p)
    plt.close(fig)
    paths["fig2"] = str(p.relative_to(OUTPUTS))

    # ---- Figure 3: scenario comparison ----
    short_names = {
        "baseline": "Baseline",
        "S1_headway_rationalization": "S1 30-min fix",
        "S2_frequency_optimization": "S2 Frequency opt.",
        "S3_fleet_expansion": "S3 +10% hours",
        "S4_bus_priority": "S4 Bus priority",
        "S4b_priority_plus_reinvest": "S4b Priority+reinvest",
        "S5_network_consolidation": "S5 Consolidation",
        "S6_equity_frequency_optimization": "S6 Equity-weighted",
    }
    md = metrics_df[metrics_df.scenario.isin(short_names)].copy()
    md["label"] = md.scenario.map(short_names)
    colors = plt.cm.tab10(np.linspace(0, 1, len(md)))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    ax = axes[0, 0]
    ax.barh(md.label, md.boardings_change_pct, color=colors)
    ax.axvline(0, color="black", lw=0.7)
    ax.set_xlabel("Weekday boardings change vs baseline (%)")
    ax.set_title("Ridership")
    ax.invert_yaxis()
    ax = axes[0, 1]
    ax.barh(md.label, md.service_hours_change_pct, color=colors)
    ax.axvline(0, color="black", lw=0.7)
    ax.set_xlabel("Weekday vehicle-hours change vs baseline (%)")
    ax.set_title("Service hours")
    ax.invert_yaxis()
    ax = axes[1, 0]
    ax.barh(md.label, md.avg_journey_min, color=colors)
    ax.axvline(baseline_res.metrics["avg_journey_min"], color="black", ls="--", lw=1, label="Baseline")
    ax.set_xlabel("Average journey time (minutes)")
    ax.set_title("Travel time")
    ax.invert_yaxis()
    ax = axes[1, 1]
    ax.barh(md.label, md.peak_blocks_est, color=colors)
    ax.axvline(FLEET_SIZE, color="firebrick", ls="--", lw=1.2, label=f"Fleet = {FLEET_SIZE}")
    ax.axvline(1627, color="gray", ls=":", lw=1.2, label="Baseline scheduled = 1627")
    ax.set_xlabel("Estimated peak scheduled buses")
    ax.set_title("Fleet requirement")
    ax.invert_yaxis()
    ax.legend(fontsize=7)
    fig.tight_layout()
    p = FIGURES / "fig3_scenarios.png"
    fig.savefig(p)
    plt.close(fig)
    paths["fig3"] = str(p.relative_to(OUTPUTS))

    # ---- Figure 4: schedule changes ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, sname, title in [
        (axes[0], "S2_frequency_optimization", "S2: baseline vs optimized headway"),
        (axes[1], "S1_headway_rationalization", "S1: 20-40 min band -> 15 or 45 min"),
    ]:
        sd = next(s for s in scenario_defs if s.name == sname)
        nh = sc.target_headways(m, sd.factors)
        mask = np.isfinite(m.base_headway) & (m.base_service_hours > 0)
        r_idx, p_idx = np.where(mask)
        if sname.startswith("S2"):
            prod = baseline_res.route_boardings_period / np.maximum(m.base_service_hours, 1e-9)
            c = prod[r_idx, p_idx]
            sca = ax.scatter(m.base_headway[r_idx, p_idx], nh[r_idx, p_idx], c=c, s=m.base_service_hours[r_idx, p_idx] / 15 + 5, cmap="viridis", alpha=0.8)
            fig.colorbar(sca, ax=ax, label="Baseline riders / vehicle-hour")
        else:
            moved_up = sd.factors[r_idx, p_idx] > 1.05
            moved_dn = sd.factors[r_idx, p_idx] < 0.95
            col = np.where(moved_up, "tab:green", np.where(moved_dn, "tab:red", "lightgray"))
            ax.scatter(m.base_headway[r_idx, p_idx], nh[r_idx, p_idx], c=col, s=20, alpha=0.8)
        lims = [2, min(max(m.base_headway[mask].max(), 120), 500)]
        ax.plot(lims, lims, color="black", ls="--", lw=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(2, 300)
        ax.set_ylim(2, 300)
        ax.set_xlabel("Baseline headway (min)")
        ax.set_ylabel("Scenario headway (min)")
        ax.set_title(title)
    fig.tight_layout()
    p = FIGURES / "fig4_schedule_changes.png"
    fig.savefig(p)
    plt.close(fig)
    paths["fig4"] = str(p.relative_to(OUTPUTS))

    # ---- Figure 5: equity ----
    eq_md = metrics_df[metrics_df.scenario.isin(short_names) & (metrics_df.scenario != "baseline")].copy()
    eq_md["label"] = eq_md.scenario.map(short_names)
    # per quartile table for bar charts from equity_dfs
    rows = []
    for sname, df in equity_dfs.items():
        ca = df[df.quartile.notna()]
        g = (
            ca.groupby("quartile", observed=True)
            .agg(boardings=("boardings", "sum"), base_boardings=("base_boardings", "sum"), service_hours=("service_hours", "sum"), base_service_hours=("base_service_hours", "sum"))
            .reset_index()
        )
        g["scenario"] = sname
        g["ridership_change_pct"] = (g.boardings / g.base_boardings - 1) * 100
        g["service_hours_change_pct"] = (g.service_hours / g.base_service_hours - 1) * 100
        rows.append(g)
    eq_long = pd.concat(rows)
    eq_long["label"] = eq_long.scenario.map(short_names)
    keys = [k for k in short_names if k != "baseline" and k in eq_long.scenario.unique()]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes = axes.ravel()
    for ax, col, title in [
        (axes[0], "ridership_change_pct", "Ridership change by Chicago income quartile"),
        (axes[1], "service_hours_change_pct", "Service-hour change by Chicago income quartile"),
    ]:
        sub = eq_long[eq_long.scenario.isin(keys)]
        piv = sub.pivot(index="label", columns="quartile", values=col).reindex([short_names[k] for k in keys])
        x = np.arange(len(piv))
        width = 0.2
        for j, q in enumerate(["Q1", "Q2", "Q3", "Q4"]):
            ax.bar(x + (j - 1.5) * width, piv[q], width, label=f"{q}" + (" (lowest)" if q == "Q1" else " (highest)" if q == "Q4" else ""))
        ax.axhline(0, color="black", lw=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(piv.index, rotation=25, ha="right", fontsize=7)
        ax.set_ylabel("Change vs baseline (%)")
        ax.set_title(title)
        ax.legend(fontsize=7, ncol=2)
    ca_geo = gpd.read_file(RAW / "community_areas.geojson").to_crs(4326)
    ca_geo["zone_id"] = "CA_" + ca_geo.community.str.upper().str.strip()
    for ax, sname, title in [
        (axes[2], "S2_frequency_optimization", "S2 ridership change by community area"),
        (axes[3], "S5_network_consolidation", "S5 ridership change by community area"),
    ]:
        base = baseline_res.zone_boardings
        res = results[sname]
        change = np.divide(res.zone_boardings - base, base, out=np.zeros_like(base), where=base > 0) * 100
        zdf = pd.DataFrame({"zone_id": m.zone_ids, "change": change})
        gdf = ca_geo.merge(zdf, on="zone_id", how="left")
        gdf.plot(
            column="change",
            ax=ax,
            cmap="RdBu_r",
            legend=True,
            legend_kwds={"label": "Boardings change (%)", "shrink": 0.8},
            edgecolor="white",
            linewidth=0.3,
            vmin=-30,
            vmax=30,
        )
        ax.set_axis_off()
        ax.set_title(title)
    fig.tight_layout()
    p = FIGURES / "fig5_equity.png"
    fig.savefig(p)
    plt.close(fig)
    paths["fig5"] = str(p.relative_to(OUTPUTS))

    # ---- Figure 6: elasticity validation ----
    mults = [0.85, 0.925, 1.0, 1.10, 1.20]
    boardings = []
    for mf in mults:
        fac = np.ones((m.nr, m.np)) * mf
        if mf == 1.0:
            r = baseline_res
        else:
            r = m.evaluate(fac, calib, name=f"elasticity_{mf}")
        boardings.append(r.metrics["boardings"] / baseline_res.metrics["boardings"])
    logf = np.log(mults)
    logb = np.log(boardings)
    slope, intercept = np.polyfit(logf, logb, 1)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(mults, boardings, "o-", color="#1d3557", label="Digital twin response")
    ax.axvspan(1.0, 1.0, color="none")
    xline = np.linspace(min(mults), max(mults), 50)
    ax.plot(xline, np.exp(intercept + slope * np.log(xline)), "--", color="#e63946", label=f"Log-log slope = {slope:.2f}")
    ax.set_xlabel("Uniform schedule frequency multiplier")
    ax.set_ylabel("Weekday boardings index (baseline = 1)")
    ax.set_title(
        f"Frequency elasticity check: slope={slope:.2f} (target {TARGET_FREQUENCY_ELASTICITY:.2f})\n"
        "published bus service elasticities typically 0.3-0.8"
    )
    ax.legend()
    fig.tight_layout()
    p = FIGURES / "fig6_elasticity.png"
    fig.savefig(p)
    plt.close(fig)
    paths["fig6"] = str(p.relative_to(OUTPUTS))
    validation["elasticity_curve"] = {"multipliers": mults, "boardings_index": boardings, "slope": float(slope)}
    return paths


def write_report(
    m: TransitModel,
    calib: dict,
    validation: dict,
    baseline_res,
    scenario_metrics: pd.DataFrame,
    scenario_defs: list[sc.ScenarioDef],
    results: dict,
    fig_paths: dict[str, str],
    baseline_route_df: pd.DataFrame,
    baseline_zone_df: pd.DataFrame,
) -> str:
    base_row = scenario_metrics[scenario_metrics.scenario == "baseline"].iloc[0]
    lines: list[str] = []
    lines.append("# Optimizing the CTA Bus System: Data, Digital Twin, and Scenarios\n")
    lines.append("## Executive summary\n")
    s2 = scenario_metrics.set_index("scenario").loc["S2_frequency_optimization"]
    s4b = scenario_metrics.set_index("scenario").loc["S4b_priority_plus_reinvest"]
    s5 = scenario_metrics.set_index("scenario").loc["S5_network_consolidation"]
    s3 = scenario_metrics.set_index("scenario").loc["S3_fleet_expansion"]
    lines.append(
        f"- **Baseline.** The December 2026 GTFS schedule provides {baseline_res.metrics['service_hours']:,.0f} weekday "
        f"vehicle-hours on 124 bus routes, with {baseline_res.metrics['peak_blocks_est']:,.0f} peak scheduled buses out of a "
        f"{FLEET_SIZE:,}-bus fleet. Calibrated average weekday ridership is {baseline_res.metrics['boardings']:,.0f} boardings "
        f"(CTA trailing-12-month average; {NTD_UPT/1e6:.1f} million bus rides/year in 2025)."
    )
    lines.append(
        f"- **Service-neutral optimization works.** Reallocating the same weekday service hours to higher-ridership route-periods "
        f"(S2) raises simulated ridership by **{s2.boardings_change_pct:+.1f}%** with no added service hours and {s2.peak_blocks_est:,.0f} "
        f"peak buses (within the {FLEET_SIZE:,} fleet), reducing average journey time from {base_row.avg_journey_min:.1f} to {s2.avg_journey_min:.1f} minutes."
    )
    lines.append(
        f"- **Bus priority + reinvestment is the largest lever modeled.** A 15% runtime reduction on the top 20 routes "
        f"(carrying {validation['top20_ridership_share']*100:.0f}% of boardings) and reinvesting freed hours (S4b) raises simulated ridership by "
        f"**{s4b.boardings_change_pct:+.1f}%** at constant operating cost, holding peak buses to {s4b.peak_blocks_est:,.0f}."
    )
    lines.append(
        f"- **New operating hours help but consume fleet headroom.** A 10% service-hour increase (S3) yields **{s3.boardings_change_pct:+.1f}%** "
        f"ridership and would require {s3.peak_blocks_est:,.0f} peak buses, leaving {s3.fleet_spare:,.0f} spare buses in the "
        f"{FLEET_SIZE:,}-bus fleet; the marginal annual cost is about ${s3.incremental_cost_per_added_rider_usd:.2f} per added ride."
    )
    s6 = scenario_metrics.set_index("scenario").loc["S6_equity_frequency_optimization"]
    lines.append(
        f"- **Network consolidation (S5)** yields {s5.boardings_change_pct:+.1f}% ridership by dropping up to 10 low-productivity routes "
        f"and reallocating their hours, but the equity trade-off matters: Q1 (lowest-income) Chicago community areas see "
        f"{s5.q1_ridership_change_pct:+.1f}% ridership vs {s5.q4_ridership_change_pct:+.1f}% in Q4. The equity-weighted S6 alternative gives "
        f"**{s6.q1_ridership_change_pct:+.1f}%** ridership in Q1 and raises Q1's share of Chicago boardings to {s6.q1_ridership_share_pct:.1f}% "
        f"(from {s6.q1_base_ridership_share_pct:.1f}%) while retaining {s6.boardings_change_pct:+.1f}% system ridership."
    )
    lines.append(
        "- **Model validation.** Baseline calibrated route boardings correlate r="
        f"{validation['route_corr']:.3f} with observed route ridership (weighted MAPE {validation['route_wmape_pct']:.1f}%), "
        f"zone boardings correlate r={validation['zone_corr_target']:.3f} with stop-usage-derived targets, and the baseline model averages "
        f"{validation['avg_unlinked_trip_miles']:.2f} passenger miles per boarding vs the NTD 2025 observed {EXPECTED_UNLINKED_TRIP_MILES:.2f} miles.\n"
    )

    lines.append("## 1. Data and system constraints\n")
    lines.append("All inputs are public and reproducible with `uv run python src/download_data.py && uv run python src/build_data.py`.\n")
    lines.append("| Constraint / input | Value | Source |")
    lines.append("|---|---:|---|")
    lines.append(f"| Bus fleet | {CTA_FACTS_2026['buses']:,} buses | CTA Facts at a Glance (2026) |")
    lines.append(f"| Bus routes | {CTA_FACTS_2026['bus_routes']} (CTA); 124 in GTFS schedule | CTA Facts; GTFS |")
    lines.append(f"| Bus stops | {CTA_FACTS_2026['bus_stops']:,} (CTA); 10,635 served on modeled weekday | CTA Facts; GTFS |")
    lines.append(f"| Scheduled weekday trips | 19,270 (GTFS) vs {CTA_FACTS_2026['bus_trips_per_day']:,} (CTA Facts) | GTFS; CTA Facts |")
    lines.append(f"| Weekday revenue vehicle-hours | {baseline_res.metrics['service_hours']:,.0f} | GTFS representative weekday (2027-01-13) |")
    lines.append(f"| Peak scheduled blocks | {baseline_res.metrics['peak_blocks_est']:,.0f} ({baseline_res.metrics['fleet_utilization_pct'] if 'fleet_utilization_pct' in baseline_res.metrics else baseline_res.metrics['peak_blocks_est']/FLEET_SIZE*100:.0f}% of fleet; {baseline_res.metrics['fleet_spare']:,.0f} spare) | GTFS block/chained-trip intervals |")
    lines.append(f"| 2025 bus operating expense | ${NTD_OPEX/1e9:.3f}B | NTD 2025 Agency Profile |")
    lines.append(f"| 2025 bus vehicle revenue hours | {NTD_VRH:,.0f} | NTD 2025 |")
    lines.append(f"| Cost per vehicle revenue hour | ${NTD_COST_VRH:.2f} | NTD 2025 |")
    lines.append(f"| Cost per unlinked trip | ${NTD_2025_BUS['cost_per_upt_usd']:.2f} | NTD 2025 |")
    lines.append(f"| 2025 bus unlinked passenger trips | {NTD_UPT:,.0f} | NTD 2025 |")
    lines.append(f"| Average bus trip length | {EXPECTED_UNLINKED_TRIP_MILES:.2f} miles/boarding | NTD 2025 passenger miles / UPT |")
    lines.append(f"| Trailing-12m avg weekday bus rides (124 routes) | {baseline_res.metrics['boardings']:,.0f} | CTA monthly route ridership (Nov 2025-Oct 2026) |")
    lines.append(f"| Oct 2026 avg weekday bus rides | {validation['oct2026_avg_weekday']:,.0f} | CTA monthly route ridership |")
    lines.append(f"| Commute OD flows modeled (LODES 2024) | {validation['lodes_trips']:,} trips across {m.nz} zones | LEHD LODES8 IL main |")
    lines.append("")
    lines.append(
        "The modeled zone system has 77 Chicago community areas and 28 suburban municipality zones (105 total) built from "
        "LODES 2024 tract-to-tract commute flows and ACS 5-year community-area demographics. Bus stop usage from CTA's "
        "October 2012 weekday stop dataset provides the stop-level spatial distribution, scaled to current route ridership.\n"
    )
    lines.append(
        "**Primary sources:** CTA GTFS (`https://www.transitchicago.com/downloads/sch_data/google_transit.zip`), "
        "CTA ridership datasets on Chicago Open Data (`bynn-gwxy`, `jyb9-n7fm`, `mq3i-nnqe`, `6iiy-9s97`), "
        "ACS community-area table (`t68z-cikk`), LEHD LODES8 Illinois main OD 2024 "
        "(`https://lehd.ces.census.gov/data/lodes/LODES8/il/od/il_od_main_JT00_2024.csv.gz`), TIGER 2024 tract/place "
        "boundaries, CTA Facts at a Glance 2026, and the FTA NTD 2025 CTA agency profile (NTD ID 50066).\n"
    )

    lines.append("## 2. Baseline metrics and digital twin\n")
    lines.append("The digital twin is a zone-based frequency assignment model:\n")
    lines.append(
        "- **Supply:** GTFS route-zone runtimes (median observed scheduled runtimes) and route-zone frequencies by five time "
        "periods (AM peak, midday, PM peak, evening, night).\n"
        "- **Demand:** LODES commute OD weighted toward transit-propensity zones from stop usage, combined with a doubly-constrained "
        "local non-work gravity component (period-specific commute/non-work shares).\n"
        "- **Choice:** Recursive-logit assignment on a zone-route graph with wait time = 1.2 x half-headway, perceived wait weight 1.5, "
        f"transfer penalty {TRANSFER_PENALTY_MIN:.0f} min, access/egress walks, "
        "in-vehicle time, and calibrated route utility offsets.\n"
        "- **Demand response:** Generalized-cost changes scale OD demand with a power-law elasticity calibrated so a uniform 1% frequency "
        f"increase raises ridership by {TARGET_FREQUENCY_ELASTICITY:.2f}% (realized baseline check: {validation['realized_elasticity']:.3f}).\n"
    )
    lines.append("| Baseline indicator | Value |")
    lines.append("|---|---:|")
    lines.append(f"| Average weekday boardings (calibrated) | {base_row.boardings:,.0f} |")
    lines.append(f"| Linked person-trips | {base_row.linked_trips:,.0f} |")
    lines.append(f"| Boardings per linked trip | {base_row.boardings_per_trip:.3f} |")
    lines.append(f"| Transfer rate (transfer boardings / all boardings) | {base_row.transfer_rate*100:.1f}% |")
    lines.append(f"| Average in-vehicle time | {base_row.avg_ivt_min:.1f} min |")
    lines.append(f"| Average wait time | {base_row.avg_wait_min:.1f} min |")
    lines.append(f"| Average walk + transfer time | {base_row.avg_walk_transfer_min:.1f} min |")
    lines.append(f"| Average journey time | {base_row.avg_journey_min:.1f} min |")
    lines.append(f"| Average trip length (passenger miles/boarding) | {validation['avg_unlinked_trip_miles']:.2f} mi (NTD target {EXPECTED_UNLINKED_TRIP_MILES:.2f}) |")
    lines.append(f"| Mean route load factor (planning capacity 60/bus) | {base_row.mean_load_factor:.2f} |")
    lines.append(f"| Annualized ridership (NTD 2025 scaling) | {base_row.annual_ridership/1e6:.1f} million |")
    lines.append(f"| Annualized operating cost | ${base_row.annual_operating_cost_usd/1e9:.3f}B |")
    lines.append(f"| Cost per rider | ${base_row.cost_per_rider_usd:.2f} |")
    lines.append(f"| Route fit vs observed (r / weighted MAPE) | {validation['route_corr']:.3f} / {validation['route_wmape_pct']:.1f}% |")
    lines.append(f"| Zone fit vs stop-usage target (r) | {validation['zone_corr_target']:.3f} |")
    lines.append(f"| Zone fit vs raw 2012 stop boardings (r) | {validation['zone_corr_2012']:.3f} |")
    lines.append("")
    lines.append(f"![Baseline service overview]({fig_paths['fig1']})\n")
    lines.append(f"![Model validation and spatial demand]({fig_paths['fig2']})\n")
    lines.append(f"![Frequency elasticity validation]({fig_paths['fig6']})\n")

    lines.append("## 3. Baseline operating metrics by top routes\n")
    lines.append("Top 15 routes by observed average weekday boardings:\n")
    lines.append("| Route | Name | Weekday boardings | Vehicle-hours | Riders/hour | Avg load factor |")
    lines.append("|---|---|---:|---:|---:|---:|")
    top15 = baseline_route_df.sort_values("observed_avg_weekday", ascending=False).head(15)
    for _, r in top15.iterrows():
        lines.append(
            f"| {r.route} | {r.route_name} | {r.observed_avg_weekday:,.0f} | {r.service_hours:,.1f} | {r.riders_per_service_hour:.1f} | {r.load_factor:.2f} |"
        )
    lines.append("")
    lines.append(
        f"Service is highly concentrated: the top 15 routes carry {top15.observed_avg_weekday.sum()/baseline_route_df.observed_avg_weekday.sum()*100:.1f}% "
        f"of weekday boardings and use {top15.service_hours.sum()/baseline_route_df.service_hours.sum()*100:.1f}% of service hours. "
        f"Riders per vehicle-hour ranges from {baseline_route_df.riders_per_service_hour.min():.1f} to {baseline_route_df.riders_per_service_hour.max():.1f}.\n"
    )

    pretty_names = {
        "baseline": "Baseline",
        "S1_headway_rationalization": "S1 Headway rationalization",
        "S2_frequency_optimization": "S2 Frequency optimization",
        "S3_fleet_expansion": "S3 +10% hours expansion",
        "S4_bus_priority": "S4 Bus priority",
        "S4b_priority_plus_reinvest": "S4b Priority + reinvest",
        "S5_network_consolidation": "S5 Network consolidation",
        "S6_equity_frequency_optimization": "S6 Equity-weighted optimization",
    }
    short_desc = {
        "baseline": "Current Dec 2026 GTFS schedule",
        "S1_headway_rationalization": "20-40 min headway cells -> 15 or 45 min; hours neutral",
        "S2_frequency_optimization": "Continuous frequency optimization; hours neutral, fleet cap",
        "S3_fleet_expansion": "Frequency optimization with +10% service hours",
        "S4_bus_priority": "15% faster runtimes on top 20 routes",
        "S4b_priority_plus_reinvest": "15% faster top 20 routes + reinvest freed hours",
        "S5_network_consolidation": "Drop 10 lowest-productivity routes; reallocate hours",
        "S6_equity_frequency_optimization": "Equity-weighted frequency optimization; hours neutral",
    }
    lines.append("## 4. Scenarios and results\n")
    lines.append("| Scenario | Intervention | Boardings/day | Δ ridership | Service hrs/day | Δ hours | Avg journey (min) | Peak buses | Annual cost ($M) | Cost/rider |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, row in scenario_metrics.iterrows():
        label = pretty_names.get(row.scenario, row.scenario)
        lines.append(
            f"| {label} | {short_desc.get(row.scenario, row.description)} | {row.boardings:,.0f} | {row.boardings_change_pct:+.2f}% | {row.service_hours:,.0f} | "
            f"{row.service_hours_change_pct:+.1f}% | {row.avg_journey_min:.1f} | {row.peak_blocks_est:,.0f} | "
            f"${row.annual_operating_cost_usd/1e6:,.0f}M | ${row.cost_per_rider_usd:.2f} |"
        )
    lines.append("")
    lines.append("### Demand elasticity sensitivity for S2\n")
    lines.append("| Assumed frequency elasticity | S2 ridership Δ | Avg wait (min) | Avg journey (min) |")
    lines.append("|---:|---:|---:|---:|")
    for r in validation.get("s2_elasticity_sensitivity", []):
        lines.append(
            f"| {r['elasticity_target']:.2f} | {r['boardings_change_pct']:+.2f}% | {r['avg_wait_min']:.2f} | {r['avg_journey_min']:.2f} |"
        )
    lines.append("")
    lines.append(f"![Scenario comparison]({fig_paths['fig3']})\n")
    lines.append(f"![Schedule changes]({fig_paths['fig4']})\n")
    lines.append("### Scenario notes\n")
    for sd in scenario_defs:
        det = sd.details or {}
        extra = ""
        if sd.name == "S1_headway_rationalization":
            extra = (
                f" {det.get('upgraded_to_15min',0)} of {det.get('band_cells',0)} route-periods with 20-40 min scheduled "
                f"headways were upgraded to 15 min and {det.get('downgraded_to_45min',0)} moved to 45 min; the net "
                f"{abs(det.get('band_net_service_hours_change',0)):.0f} vehicle-hours saved in the band were reallocated across "
                f"{det.get('nonband_cells_changed',0)} higher-productivity non-band route-periods so total hours stayed constant."
            )
        elif sd.name == "S5_network_consolidation":
            extra = (
                f" Discontinued routes: {', '.join(det.get('removed_routes', []))} "
                f"({det.get('removed_route_service_hours',0):.0f} weekday vehicle-hours, reallocated to remaining routes)."
            )
        elif sd.name in ("S4_bus_priority", "S4b_priority_plus_reinvest"):
            extra = f" Top 20 routes carry {det.get('ridership_share',0)*100:.1f}% of baseline boardings."
        lines.append(f"- **{sd.name}** — {sd.description}{extra}")
    lines.append("")

    lines.append("## 5. Equity analysis\n")
    lines.append(
        "Chicago community areas are grouped into quartiles by approximate median household income. Q1 is the lowest-income quartile. "
        "Ridership is measured where riders board; service hours are allocated to zones in proportion to route boardings by zone.\n"
    )
    lines.append("| Scenario | Q1 ridership Δ | Q4 ridership Δ | Q1 service-hours Δ | Q4 service-hours Δ | Q1 share of CA boardings |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for _, row in scenario_metrics.iterrows():
        lines.append(
            f"| {pretty_names.get(row.scenario, row.scenario)} | {row.q1_ridership_change_pct:+.1f}% | {row.q4_ridership_change_pct:+.1f}% | "
            f"{row.q1_service_hours_change_pct:+.1f}% | {row.q4_service_hours_change_pct:+.1f}% | {row.q1_ridership_share_pct:.1f}% (base {row.q1_base_ridership_share_pct:.1f}%) |"
        )
    lines.append("")
    ca_mask = (m.zones.zone_type == "chicago_ca").to_numpy()
    ca_names = m.zones.zone_name.to_numpy()
    for sname, label in [
        ("S2_frequency_optimization", "S2"),
        ("S5_network_consolidation", "S5"),
    ]:
        ch = np.divide(
            results[sname].zone_boardings - baseline_res.zone_boardings,
            baseline_res.zone_boardings,
            out=np.zeros(m.nz),
            where=baseline_res.zone_boardings > 0,
        ) * 100
        order = np.argsort(ch)
        ca_order = [i for i in order if ca_mask[i]]
        worst = ", ".join(f"{ca_names[i]} ({ch[i]:+.0f}%)" for i in ca_order[:3])
        best = ", ".join(f"{ca_names[i]} ({ch[i]:+.0f}%)" for i in ca_order[-3:][::-1])
        lines.append(
            f"- **{label} local distribution:** largest community-area gains: {best}; largest losses: {worst}. "
            "Average quartile results hide these corridor-level losses, which is why coverage/equity guardrails matter."
        )
    lines.append("")
    lines.append(f"![Equity analysis]({fig_paths['fig5']})\n")

    lines.append("## 6. Recommendations\n")
    lines.append(
        "1. **Reallocate frequencies before adding budget (S2/S6).** The largest no-cost ridership gains come from moving service "
        "hours out of low-productivity route-periods into high-productivity corridors; an equity-weighted variant can capture much "
        "of the gain while protecting lowest-income neighborhoods.\n"
    )
    lines.append(
        "2. **Prioritize bus speed on high-ridership corridors (S4/S4b).** Recovering scheduled-vs-actual speed gap "
        "(scheduled speeds average ~10.9 mph vs ~9.1 mph in NTD) and reducing runtimes on the top 20 routes has strong leverage, "
        "and freed vehicle-hours can be reinvested into frequency. Capital costs of bus lanes/signal priority are not included here.\n"
    )
    lines.append(
        "3. **Use the 385-bus spare fleet selectively.** A 10% service-hour expansion still fits within the 2,012-bus fleet in the "
        "model, but leaves only 64 spare buses and has a material marginal cost; target expansion to route-periods where headways "
        "are long and ridership per vehicle-hour is high.\n"
    )
    lines.append(
        "4. **Apply coverage and equity guardrails to consolidation.** Dropping low-productivity routes (S5) improves average ridership "
        "but can reduce service in lower-income areas; combine only with explicit replacement service or the S6 equity weighting.\n"
    )
    lines.append(
        "5. **Measure stop-level and time-of-day ridership before implementation.** The 2012 stop-level distribution and aggregate "
        "frequency elasticity are the main sources of uncertainty; a 2026 stop-level/APC validation and a small set of pilot "
        "frequency changes would sharpen the model.\n"
    )

    lines.append("## 7. Limitations\n")
    lines.append(
        "- The demand model uses LODES commute flows plus a local non-work gravity component; it does not model rail as a competing "
        "mode or exact schedule/transfer coordination. Route biases absorb unobserved route attractiveness.\n"
        "- Stop-level spatial demand is inferred from CTA's October 2012 weekday stop usage scaled to 2026 route totals; neighborhood "
        "boarding patterns may have shifted, and the high zone-fit correlation is partly in-sample because the zone target is built "
        "from the same stop dataset. The 2012 dataset does not give route-to-route OD, so OD is synthesized from LODES + gravity "
        "constraints.\n"
        "- The service-hour budget and fleet constraints use the December 2026 GTFS schedule and published CTA/NTD 2025-2026 values. "
        "Cost changes scale with weekday vehicle-hours; garage capacity, capital costs, and fare revenue are not modeled.\n"
        "- Frequency elasticity is calibrated to 0.45 (published bus service elasticities typically 0.3-0.8); scenario results are "
        "sensitivity-tested in the model. Schedule changes are continuous multipliers; real schedules require integer trips, crew "
        "rostering, and garage assignment.\n"
    )
    lines.append("## 8. Reproducibility\n")
    lines.append("```sh\nuv sync\nuv run python src/download_data.py\nuv run python src/build_data.py\nuv run python src/run_analysis.py\nuv run pytest\n```\n")
    lines.append("Outputs: `outputs/scenario_metrics.csv`, `outputs/baseline_route_metrics.csv`, `outputs/baseline_zone_metrics.csv`, "
                 "`outputs/scenario_schedule_changes.csv`, `outputs/validation.json`, and figures in `outputs/figures/`.\n")
    return "\n".join(lines)


def main() -> None:
    t0 = time.time()
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    m = TransitModel()
    print(f"Loaded model: {m.nz} zones, {m.nr} routes in {time.time()-t0:.1f}s", flush=True)

    t1 = time.time()
    calib = m.calibrate(iterations=30, damping=0.6, verbose=True)
    print(f"Calibration done in {time.time()-t1:.1f}s", flush=True)
    baseline_res = calib["baseline"]
    m._baseline_boardings = baseline_res.metrics["boardings"]
    m._baseline_hours = baseline_res.metrics["service_hours"]

    # Cache calibration for inspection/reuse.
    (OUTPUTS / "cache").mkdir(exist_ok=True)
    with open(OUTPUTS / "cache" / "calibration.pkl", "wb") as f:
        pickle.dump({"calib": calib}, f)

    # Validation numbers.
    baseline_route_df = m.route_table(baseline_res)
    baseline_route_df["diff_pct"] = baseline_route_df["diff_pct"]
    baseline_route_df.to_csv(OUTPUTS / "baseline_route_metrics.csv", index=False)
    route_corr = float(np.corrcoef(baseline_route_df.observed_avg_weekday, baseline_route_df.sim_boardings)[0, 1])
    route_log_corr = float(np.corrcoef(np.log1p(baseline_route_df.observed_avg_weekday), np.log1p(baseline_route_df.sim_boardings))[0, 1])
    route_wmape = float((baseline_route_df.sim_boardings - baseline_route_df.observed_avg_weekday).abs().sum() / baseline_route_df.observed_avg_weekday.sum() * 100)
    zone_target = m.zone_boardings_target_share * baseline_res.metrics["boardings"]
    zone_corr_target = float(np.corrcoef(zone_target, baseline_res.zone_boardings)[0, 1])
    # Raw 2012 zone boardings validation.
    b12 = pd.read_csv(RAW / "bus_stop_boardings_2012.csv", dtype={"stop_id": str})
    sz = pd.read_parquet(PROCESSED / "stops_zones.parquet")[["stop_id", "zone_id"]]
    b12 = b12.merge(sz, on="stop_id", how="inner")
    z12 = b12.groupby("zone_id").boardings.sum().reindex(m.zone_ids).fillna(0).to_numpy()
    zone_corr_2012 = float(np.corrcoef(z12, baseline_res.zone_boardings)[0, 1])
    with open(PROCESSED / "build_summary.json") as f:
        build_summary = json.load(f)
    validation = {
        "route_corr": route_corr,
        "route_log_corr": route_log_corr,
        "route_wmape_pct": route_wmape,
        "zone_corr_target": zone_corr_target,
        "zone_corr_2012": zone_corr_2012,
        "avg_unlinked_trip_miles": baseline_res.metrics["avg_trip_miles"] / baseline_res.metrics["boardings_per_trip"],
        "beta_cost": calib["beta_cost"],
        "realized_elasticity": calib["realized_uniform_frequency_elasticity"],
        "mean_log_cost_change_uniform_10pct": calib["mean_log_cost_change_uniform_10pct"],
        "demand_scale_linked_trips": calib["demand_scale"],
        "oct2026_avg_weekday": build_summary["ridership"]["oct2026_avg_weekday"],
        "lodes_trips": build_summary["lodes"]["lodes_in_zone_trips"],
        "lodes_od_pairs": build_summary["lodes"]["od_pairs_nonzero"],
        "calibration_history": calib["history"],
        "biases_at_lower_bound": int((calib["biases"] <= -9.99).sum()),
        "biases_at_upper_bound": int((calib["biases"] >= 29.99).sum()),
    }

    # Equity quartile lookup and baseline zone metrics.
    qlook = build_income_quartiles(m)
    base_zone_hours = zone_service_hours(m, baseline_res)
    baseline_zone_df = pd.DataFrame(
        {
            "zone_id": m.zone_ids,
            "zone_name": m.zones.zone_name.values,
            "zone_type": m.zones.zone_type.values,
            "population": m.zones.total_population.values,
            "median_household_income_approx": m.zones.median_household_income_approx.values,
            "low_income_share": m.zones.low_income_share.values,
            "nonwhite_share": m.zones.nonwhite_share.values,
            "income_quartile": qlook.reindex(m.zone_ids).values,
            "boardings": baseline_res.zone_boardings,
            "service_hours_allocated": base_zone_hours,
            "boardings_per_capita": baseline_res.zone_boardings / m.zones.total_population.values,
        }
    )
    baseline_zone_df.to_csv(OUTPUTS / "baseline_zone_metrics.csv", index=False)

    # Build and evaluate scenarios.
    scenario_defs: list[sc.ScenarioDef] = [
        sc.scenario_30min_band(m, baseline_res),
        sc.scenario_frequency_optimization(m, baseline_res),
        sc.scenario_expansion(m, baseline_res, budget_increase=0.10),
        sc.scenario_bus_priority(m, baseline_res, top_n=20, speed_gain=0.15, reinvest=False),
        sc.scenario_bus_priority(m, baseline_res, top_n=20, speed_gain=0.15, reinvest=True),
        sc.scenario_network_consolidation(m, baseline_res, max_routes=10, productivity_cutoff=22.0),
        sc.scenario_equity_optimization(m, baseline_res, equity_weight=1.0),
    ]
    results: dict[str, SimResult] = {"baseline": baseline_res}
    metrics_rows = []
    base_met = extended_metrics(m, baseline_res, "baseline", "Current Dec 2026 GTFS schedule")
    base_met.update(
        {k: v for k, v in equity_metrics(m, qlook, baseline_res, base_zone_hours, baseline_res)[0].items()}
    )
    metrics_rows.append(base_met)
    schedule_rows = []
    equity_dfs: dict[str, pd.DataFrame] = {}
    for sd in scenario_defs:
        r = m.evaluate(sd.factors, calib, name=sd.name, runtime_factors=sd.runtime_factors)
        results[sd.name] = r
        row = extended_metrics(m, r, sd.name, sd.description)
        eqm, eqdf = equity_metrics(m, qlook, baseline_res, base_zone_hours, r, sd.runtime_factors)
        row.update(eqm)
        metrics_rows.append(row)
        equity_dfs[sd.name] = eqdf
        rtf = np.ones(m.nr) if sd.runtime_factors is None else sd.runtime_factors
        nh = sc.target_headways(m, sd.factors)
        rr, pp = np.where(np.isfinite(m.base_headway) & (m.base_service_hours > 0))
        sched = pd.DataFrame(
            {
                "scenario": sd.name,
                "route": [m.route_ids[i] for i in rr],
                "period": [m.periods[j] for j in pp],
                "baseline_headway_min": m.base_headway[rr, pp],
                "scenario_headway_min": nh[rr, pp],
                "factor": sd.factors[rr, pp],
                "runtime_factor": rtf[rr],
                "baseline_service_hours": m.base_service_hours[rr, pp],
                "scenario_service_hours": m.base_service_hours[rr, pp] * sd.factors[rr, pp] * rtf[rr],
            }
        )
        schedule_rows.append(sched)
    scenario_metrics = pd.DataFrame(metrics_rows)
    scenario_metrics.to_csv(OUTPUTS / "scenario_metrics.csv", index=False)
    pd.concat(schedule_rows, ignore_index=True).to_csv(OUTPUTS / "scenario_schedule_changes.csv", index=False)

    # Sensitivity of S2 to demand elasticity assumption (0.30 and 0.60 targets).
    s2_def = next(sd for sd in scenario_defs if sd.name == "S2_frequency_optimization")
    sens_rows = []
    for target_e in [0.30, 0.45, 0.60]:
        beta = calib["beta_cost"] * target_e / TARGET_FREQUENCY_ELASTICITY
        if abs(target_e - TARGET_FREQUENCY_ELASTICITY) < 1e-9:
            sens_res = results["S2_frequency_optimization"]
        else:
            sens_res = m.evaluate(s2_def.factors, calib, name=f"S2_elast_{target_e}", beta_override=beta)
        sens_rows.append(
            {
                "elasticity_target": target_e,
                "beta_cost_used": beta,
                "boardings_change_pct": (sens_res.metrics["boardings"] / baseline_res.metrics["boardings"] - 1) * 100,
                "avg_wait_min": sens_res.metrics["avg_wait_min"],
                "avg_journey_min": sens_res.metrics["avg_journey_min"],
            }
        )
    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(OUTPUTS / "sensitivity_s2_elasticity.csv", index=False)
    validation["s2_elasticity_sensitivity"] = sens_df.to_dict("records")

    # Top 20 route share for report.
    top20_share = float(
        np.sort(baseline_res.route_boardings)[::-1][:20].sum() / baseline_res.route_boardings.sum()
    )
    validation["top20_ridership_share"] = top20_share

    # Figures.
    fig_paths = make_figures(
        m,
        baseline_res,
        baseline_route_df,
        scenario_defs,
        results,
        scenario_metrics,
        equity_dfs,
        validation,
        calib,
    )
    with open(OUTPUTS / "validation.json", "w") as f:
        json.dump(validation, f, indent=2, default=str)

    report = write_report(
        m,
        calib,
        validation,
        baseline_res,
        scenario_metrics,
        scenario_defs,
        results,
        fig_paths,
        baseline_route_df,
        baseline_zone_df,
    )
    (OUTPUTS / "report.md").write_text(report)
    print(report[:3000])
    print(f"\nDone in {time.time()-t0:.1f}s. Wrote outputs/report.md and CSV/figures.")


if __name__ == "__main__":
    main()
