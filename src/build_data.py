#!/usr/bin/env python3
"""Build processed GTFS, ridership, equity, and commute-OD tables.

Run after src/download_data.py. Writes Parquet/JSON files to data/processed/.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import duckdb
import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point

from common import (
    CTA_FACTS_2026,
    NTD_2025_BUS,
    PERIOD_DEMAND_SHARE,
    PERIOD_MINUTES,
    PERIOD_NAMES,
    PERIODS,
    PROCESSED,
    RAW,
    SATURDAY_DATE,
    SUNDAY_DATE,
    WEEKDAY_DATE,
)


def parse_gtfs_time(values: pd.Series) -> pd.Series:
    """Convert HH:MM:SS (possibly >=24h) strings to seconds since midnight."""
    parts = values.astype(str).str.split(":", expand=True).astype(int)
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def period_of_seconds(sec: np.ndarray | pd.Series) -> np.ndarray:
    hour = (np.asarray(sec) // 3600) % 24
    out = np.full(len(hour), "night", dtype=object)
    out[(hour >= 6) & (hour < 9)] = "am_peak"
    out[(hour >= 9) & (hour < 15)] = "midday"
    out[(hour >= 15) & (hour < 18)] = "pm_peak"
    out[(hour >= 18) & (hour < 22)] = "evening"
    return out


def active_services(date: str) -> list[str]:
    cal = pd.read_csv(RAW / "gtfs" / "calendar.txt", dtype=str)
    cd = pd.read_csv(RAW / "gtfs" / "calendar_dates.txt", dtype=str)
    d = dt.datetime.strptime(date, "%Y%m%d").date()
    dow = d.strftime("%A").lower()
    di = int(date)
    active = set(
        cal[
            (cal[dow] == "1")
            & (cal.start_date.astype(int) <= di)
            & (cal.end_date.astype(int) >= di)
        ].service_id
    )
    for _, row in cd[cd.date == date].iterrows():
        if row.exception_type == "1":
            active.add(row.service_id)
        else:
            active.discard(row.service_id)
    return sorted(active)


def load_base_gtfs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    routes = pd.read_csv(RAW / "gtfs" / "routes.txt", dtype={"route_id": str})
    trips = pd.read_csv(
        RAW / "gtfs" / "trips.txt",
        dtype={
            "route_id": str,
            "service_id": str,
            "trip_id": str,
            "direction_id": str,
            "block_id": str,
            "shape_id": str,
        },
    )
    stops = pd.read_csv(RAW / "gtfs" / "stops.txt", dtype={"stop_id": str})
    return routes, trips, stops


def sweep_peak(intervals: pd.DataFrame, group_col: str | None = None) -> dict:
    """Return max concurrent interval count, optionally per group."""
    if intervals.empty:
        return {}
    start_col = "start" if "start" in intervals.columns else "start_sec"
    end_col = "end" if "end" in intervals.columns else "end_sec"
    df = intervals[[start_col, end_col]].rename(columns={start_col: "start", end_col: "end"}).copy()
    df["_g"] = intervals[group_col].values if group_col else "__all__"
    events = []
    for g, sub in df.groupby("_g", sort=False):
        starts = sub.start.to_numpy()
        ends = sub.end.to_numpy()
        if len(starts) == 0:
            continue
        ev = np.concatenate(
            [
                np.column_stack([starts, np.ones(len(starts))]),
                np.column_stack([ends, -np.ones(len(ends))]),
            ]
        )
        order = np.lexsort((ev[:, 1], ev[:, 0]))  # ends (-1) before starts at same time
        ev = ev[order]
        counts = np.cumsum(ev[:, 1])
        events.append((g, int(counts.max())))
    return dict(events)


def build_gtfs_metrics(
    routes: pd.DataFrame, trips: pd.DataFrame, stops: pd.DataFrame
) -> dict:
    """Compute service supply metrics, route-period frequencies, and route-zone graph."""
    bus_routes = routes[routes.route_type.astype(int) == 3].copy()
    bus_ids = set(bus_routes.route_id)
    trips["route_id"] = trips.route_id.astype(str)
    trips = trips[trips.route_id.isin(bus_ids)].copy()
    con = duckdb.connect()
    # Register trips and stops so DuckDB can scan the 352 MB stop_times.txt once.
    con.register("trips_all", trips[["trip_id", "route_id", "service_id", "direction_id", "block_id"]])
    con.execute("SET preserve_insertion_order=false")
    con.execute(
        """
        CREATE TEMP TABLE st_raw AS
        SELECT CAST(trip_id AS VARCHAR) AS trip_id,
               arrival_time, departure_time,
               CAST(stop_id AS VARCHAR) AS stop_id,
               CAST(stop_sequence AS INTEGER) AS stop_sequence,
               CAST(shape_dist_traveled AS DOUBLE) AS shape_dist_traveled,
               CAST(split_part(departure_time, ':', 1) AS INTEGER) * 3600
                 + CAST(split_part(departure_time, ':', 2) AS INTEGER) * 60
                 + CAST(split_part(departure_time, ':', 3) AS INTEGER) AS dep_sec,
               CAST(split_part(arrival_time, ':', 1) AS INTEGER) * 3600
                 + CAST(split_part(arrival_time, ':', 2) AS INTEGER) * 60
                 + CAST(split_part(arrival_time, ':', 3) AS INTEGER) AS arr_sec
        FROM read_csv_auto(?, header=true)
        """,
        [str(RAW / "gtfs" / "stop_times.txt")],
    )

    day_trip_stats: dict[str, pd.DataFrame] = {}
    day_summaries: dict[str, dict] = {}
    route_summaries: list[pd.DataFrame] = []
    weekday_stop_times: pd.DataFrame | None = None
    route_block_intervals: dict[str, pd.DataFrame] = {}
    route_trip_intervals: dict[str, pd.DataFrame] = {}

    for label, date in [
        ("weekday", WEEKDAY_DATE),
        ("saturday", SATURDAY_DATE),
        ("sunday", SUNDAY_DATE),
    ]:
        services = active_services(date)
        con.register("day_services", pd.DataFrame({"service_id": services}))
        stats = con.execute(
            """
            SELECT t.trip_id, t.route_id, t.direction_id, t.block_id,
                   MIN(st.dep_sec) AS start_sec,
                   MAX(st.dep_sec) AS end_sec,
                   MAX(st.shape_dist_traveled) AS max_dist_ft,
                   COUNT(*) AS n_stops
            FROM st_raw st
            JOIN trips_all t USING (trip_id)
            WHERE t.service_id IN (SELECT service_id FROM day_services)
            GROUP BY 1,2,3,4
            """
        ).df()
        stats["duration_h"] = (stats.end_sec - stats.start_sec) / 3600.0
        stats["miles"] = stats.max_dist_ft / 5280.0
        day_trip_stats[label] = stats
        route_stats = (
            stats.groupby("route_id")
            .agg(
                trips=("trip_id", "nunique"),
                blocks=("block_id", "nunique"),
                revenue_hours=("duration_h", "sum"),
                revenue_miles=("miles", "sum"),
                mean_trip_min=("duration_h", lambda x: x.mean() * 60),
                mean_trip_miles=("miles", "mean"),
            )
            .reset_index()
        )
        route_stats["revenue_speed_mph"] = route_stats.revenue_miles / route_stats.revenue_hours.replace(0, np.nan)
        # Peak concurrent blocks used as peak scheduled vehicle requirement.
        blk = stats.groupby("block_id").agg(start=("start_sec", "min"), end=("end_sec", "max")).reset_index()
        blk["route_id"] = stats.groupby("block_id")["route_id"].first().values
        route_block_intervals[label] = blk
        peak_blocks_by_route = sweep_peak(blk, "route_id")
        peak_trips_by_route = sweep_peak(stats, "route_id")
        route_stats["peak_blocks"] = route_stats.route_id.map(peak_blocks_by_route).fillna(0).astype(int)
        route_stats["peak_trips"] = route_stats.route_id.map(peak_trips_by_route).fillna(0).astype(int)
        route_stats["day_type"] = label
        route_summaries.append(route_stats)
        day_summaries[label] = {
            "date": date,
            "services": services,
            "trips": int(stats.trip_id.nunique()),
            "blocks": int(stats.block_id.nunique()),
            "routes": int(stats.route_id.nunique()),
            "revenue_hours": float(stats.duration_h.sum()),
            "revenue_miles": float(stats.miles.sum()),
            "peak_blocks": int(max(sweep_peak(blk).values(), default=0)),
            "peak_trips": int(max(sweep_peak(stats).values(), default=0)),
        }
        if label == "weekday":
            service_trip_ids = set(stats.trip_id)
            # Load all weekday stop times with parsed timestamps (one scan of the raw table).
            weekday_stop_times = con.execute(
                """
                SELECT st.trip_id, st.stop_id, st.stop_sequence, st.dep_sec, st.arr_sec
                FROM st_raw st
                JOIN trips_all t USING (trip_id)
                WHERE t.service_id IN (SELECT service_id FROM day_services)
                ORDER BY st.trip_id, st.stop_sequence
                """
            ).df()
            first_dep = stats.set_index("trip_id")[["start_sec", "route_id", "direction_id", "block_id"]]
            trip_period = pd.DataFrame(
                {
                    "trip_id": first_dep.index,
                    "period": period_of_seconds(first_dep.start_sec.to_numpy()),
                    "first_dep": first_dep.start_sec.to_numpy(),
                }
            )
            trip_period = trip_period.merge(
                stats[["trip_id", "route_id", "direction_id", "start_sec", "end_sec", "duration_h", "miles"]],
                on="trip_id",
                how="left",
            )
            day_trip_stats["weekday_period"] = trip_period
            route_period = (
                trip_period.groupby(["route_id", "direction_id", "period"])
                .agg(
                    trips=("trip_id", "nunique"),
                    service_hours=("duration_h", "sum"),
                    revenue_miles=("miles", "sum"),
                )
                .reset_index()
            )
            route_period["period_minutes"] = route_period.period.map(PERIOD_MINUTES)
            route_period["freq_per_hr"] = route_period.trips / (route_period.period_minutes / 60.0)
            route_period["headway_min"] = 60.0 / route_period.freq_per_hr
            day_trip_stats["route_period_freq"] = route_period
            # Peak scheduled vehicles per route by period: max concurrent trips in the period.
            route_peak_period = (
                trip_period.groupby(["route_id", "direction_id", "period"])
                .apply(
                    lambda g: pd.Series(
                        {
                            "period_peak_trips": max(
                                sweep_peak(pd.DataFrame({"start": g.start_sec, "end": g.end_sec})).values(),
                                default=0,
                            )
                        }
                    ),
                    include_groups=False,
                )
                .reset_index()
            )
            day_trip_stats["route_period_peak_trips"] = route_peak_period
        else:
            day_summaries[label]["peak_blocks"] = int(max(sweep_peak(blk).values(), default=0))

    route_day_metrics = pd.concat(
        [df.assign(day_type=k) for k, df in day_trip_stats.items() if k in ("weekday", "saturday", "sunday")],
        ignore_index=True,
    )
    route_day_metrics.to_parquet(PROCESSED / "trip_day_metrics.parquet", index=False)
    pd.concat(route_summaries, ignore_index=True).to_parquet(
        PROCESSED / "route_day_summary.parquet", index=False
    )
    day_trip_stats["route_period_freq"].to_parquet(PROCESSED / "route_period_freq.parquet", index=False)
    day_trip_stats["route_period_peak_trips"].to_parquet(
        PROCESSED / "route_period_peak_trips.parquet", index=False
    )

    # ---- Zones for stops ----
    ca = gpd.read_file(RAW / "community_areas.geojson").to_crs(4326)
    places = gpd.read_file(RAW / "il_places_2024.zip").to_crs(4326)
    weekday_stops = (
        weekday_stop_times[["stop_id"]]
        .drop_duplicates()
        .merge(stops[["stop_id", "stop_name", "stop_lat", "stop_lon"]], on="stop_id", how="left")
    )
    gs = gpd.GeoDataFrame(
        weekday_stops,
        geometry=gpd.points_from_xy(weekday_stops.stop_lon, weekday_stops.stop_lat),
        crs=4326,
    )
    gs = gpd.sjoin(gs, ca[["community", "area_numbe", "geometry"]], how="left", predicate="within")
    gs = gs.drop(columns=["index_right"])
    outside = gs[gs.community.isna()].copy()
    outside = gpd.sjoin(outside, places[["NAME", "geometry"]], how="left", predicate="within")
    outside = outside.drop(columns=["index_right"])
    # Any stop not in a name place is grouped as other suburban.
    outside["sub_place"] = outside["NAME"].fillna("Other suburbs")
    gs["sub_place"] = pd.Series([None] * len(gs), index=gs.index, dtype=object)
    gs.loc[outside.index, "sub_place"] = outside["sub_place"].astype(object)
    # Build zone labels: Chicago CAs as CA_<name>, suburbs as SUB_<place>.
    def make_zone(row: pd.Series) -> str:
        if pd.notna(row.community):
            return "CA_" + str(row.community).strip().upper()
        return "SUB_" + str(row.sub_place).strip().upper()

    gs["zone_id"] = gs.apply(make_zone, axis=1)
    stops_zones = gs[["stop_id", "stop_name", "stop_lat", "stop_lon", "zone_id", "sub_place"]].copy()
    stops_zones = stops_zones.drop_duplicates("stop_id")
    # Record zone names and type.
    zone_rows = {}
    for _, r in stops_zones.iterrows():
        zid = r.zone_id
        if zid not in zone_rows:
            if zid.startswith("CA_"):
                zone_rows[zid] = {
                    "zone_id": zid,
                    "zone_name": zid[3:].title(),
                    "zone_type": "chicago_ca",
                    "sub_place": None,
                }
            else:
                zone_rows[zid] = {
                    "zone_id": zid,
                    "zone_name": zid[4:].title(),
                    "zone_type": "suburb",
                    "sub_place": r.sub_place,
                }
    zones = pd.DataFrame(zone_rows.values())
    # Chicago community areas should all exist; make sure zeros are included.
    ca_zone_ids = {"CA_" + str(c).strip().upper() for c in ca.community}
    missing_ca = ca_zone_ids - set(zones.zone_id)
    if missing_ca:
        extra = pd.DataFrame(
            [
                {"zone_id": z, "zone_name": z[3:].title(), "zone_type": "chicago_ca", "sub_place": None}
                for z in missing_ca
            ]
        )
        zones = pd.concat([zones, extra], ignore_index=True)
    zones.to_parquet(PROCESSED / "zones_basic.parquet", index=False)
    stops_zones.to_parquet(PROCESSED / "stops_zones.parquet", index=False)

    # ---- Route-zone network: runtimes between zones and frequency by zone ----
    st = weekday_stop_times.merge(
        trips[["trip_id", "route_id", "direction_id"]], on="trip_id", how="left"
    ).merge(stops_zones[["stop_id", "zone_id"]], on="stop_id", how="left")
    assert st.zone_id.notna().all(), "all weekday bus stops must map to a zone"
    # Count trips serving each route-dir-zone-period using departure time at stop.
    # Headway uses the median gap between consecutive trips in the period (more
    # accurate when service only covers part of a long period such as night),
    # falling back to period_minutes / trips when fewer than two trips exist.
    st["period"] = period_of_seconds(st.dep_sec.to_numpy())
    trip_zone = (
        st.groupby(["route_id", "direction_id", "zone_id", "period", "trip_id"], as_index=False)
        .dep_sec.min()
    )
    # Put early-morning night trips after 22:00 so gaps across midnight are valid.
    trip_zone["t_sec"] = trip_zone.dep_sec + np.where(
        (trip_zone.period == "night") & (trip_zone.dep_sec < 6 * 3600), 24 * 3600, 0
    )

    def median_gap(times: pd.Series, period_min: float) -> float:
        vals = np.sort(times.to_numpy(dtype=float))
        if len(vals) >= 2:
            gaps = np.diff(vals) / 60.0
            gaps = gaps[gaps > 0]
            if len(gaps) > 0:
                return float(np.median(gaps))
        return float(period_min / max(len(vals), 1))

    zrows = []
    for (route_id, direction_id, zone_id, period), g in trip_zone.groupby(
        ["route_id", "direction_id", "zone_id", "period"]
    ):
        pm = PERIOD_MINUTES[period]
        hw = median_gap(g.t_sec, pm)
        zrows.append(
            {
                "route_id": route_id,
                "direction_id": direction_id,
                "zone_id": zone_id,
                "period": period,
                "trips_serving": int(len(g)),
                "period_minutes": pm,
                "headway_min": hw,
                "freq_per_hr": 60.0 / hw if hw > 0 else np.nan,
            }
        )
    zone_freq = pd.DataFrame(zrows)
    zone_freq.to_parquet(PROCESSED / "route_zone_frequency.parquet", index=False)

    # Zone-to-zone runtime along each route-direction, including intra-zone travel time.
    st = st.sort_values(["trip_id", "stop_sequence"])
    records = []
    for trip_id, g in st.groupby("trip_id", sort=False):
        route = g.route_id.iloc[0]
        direction = g.direction_id.iloc[0]
        zones_trip = g.zone_id.to_numpy()
        deps = g.dep_sec.to_numpy()
        arrs = g.arr_sec.to_numpy()
        # Start of each zone run at the departure from the first stop in that zone.
        start_idx = 0
        for i in range(1, len(zones_trip)):
            if zones_trip[i] != zones_trip[start_idx]:
                z_from = zones_trip[start_idx]
                z_to = zones_trip[i]
                runtime = (arrs[i] - deps[start_idx]) / 60.0
                if 0.2 <= runtime <= 90:
                    records.append((route, direction, z_from, z_to, runtime))
                start_idx = i
    rt = pd.DataFrame(records, columns=["route_id", "direction_id", "zone_from", "zone_to", "runtime_min"])
    runtime_edges = (
        rt.groupby(["route_id", "direction_id", "zone_from", "zone_to"])
        .runtime_min.median()
        .reset_index()
        .rename(columns={"runtime_min": "runtime_min_median"})
    )
    runtime_edges.to_parquet(PROCESSED / "route_zone_runtime.parquet", index=False)

    # Save basic weekday stop_times-derived info? Not needed after this build.
    # Terminal stop counts by route for reporting.
    stop_metrics = {
        "gtfs_bus_routes": int(trips.route_id.nunique()),
        "gtfs_bus_stops_weekday": int(weekday_stops.stop_id.nunique()),
        "gtfs_weekday_trips": int(day_summaries["weekday"]["trips"]),
        "gtfs_weekday_blocks": int(day_summaries["weekday"]["blocks"]),
        "gtfs_weekday_revenue_hours": day_summaries["weekday"]["revenue_hours"],
        "gtfs_weekday_peak_blocks": day_summaries["weekday"]["peak_blocks"],
        "gtfs_weekday_peak_trips": day_summaries["weekday"]["peak_trips"],
        "gtfs_saturday_revenue_hours": day_summaries["saturday"]["revenue_hours"],
        "gtfs_sunday_revenue_hours": day_summaries["sunday"]["revenue_hours"],
        "zones_total": int(len(zones)),
        "zones_chicago_ca": int((zones.zone_type == "chicago_ca").sum()),
        "zones_suburb": int((zones.zone_type == "suburb").sum()),
    }
    return {"day_summaries": day_summaries, "stop_metrics": stop_metrics}


def build_ridership() -> tuple[pd.DataFrame, dict]:
    """Route-level trailing-12-month ridership and headline trend metrics."""
    r = pd.read_csv(RAW / "bus_route_monthly.csv")
    r["month_beginning"] = pd.to_datetime(r.month_beginning)
    routes = pd.read_csv(RAW / "gtfs" / "routes.txt", dtype={"route_id": str})
    bus_ids = set(routes[routes.route_type.astype(int) == 3].route_id)
    last12 = r[(r.month_beginning >= "2025-11-01") & (r.month_beginning <= "2026-10-01")].copy()
    agg = (
        last12.groupby("route")
        .agg(
            route_name=("routename", "first"),
            avg_weekday=("avg_weekday_rides", "mean"),
            avg_saturday=("avg_saturday_rides", "mean"),
            avg_sunday=("avg_sunday_holiday_rides", "mean"),
            months=("month_beginning", "nunique"),
        )
        .reset_index()
    )
    agg = agg[agg.route.isin(bus_ids)].copy()
    oct26 = (
        r[r.month_beginning == "2026-10-01"][["route", "avg_weekday_rides", "monthtotal"]]
        .rename(columns={"avg_weekday_rides": "oct2026_avg_weekday", "monthtotal": "oct2026_monthtotal"})
    )
    agg = agg.merge(oct26, on="route", how="left")
    agg.to_parquet(PROCESSED / "route_ridership.parquet", index=False)

    # Recent daily trends (observed).
    d = pd.read_csv(RAW / "bus_route_daily_2015plus.csv")
    d["date"] = pd.to_datetime(d.date)
    d["year"] = d.date.dt.year
    d["month"] = d.date.dt.to_period("M")
    system_daily = d.groupby(["date", "daytype"], as_index=False)["rides"].sum()
    summary = {
        "trailing12_n_routes": int(len(agg)),
        "trailing12_avg_weekday": float(agg.avg_weekday.sum()),
        "trailing12_avg_saturday": float(agg.avg_saturday.sum()),
        "trailing12_avg_sunday": float(agg.avg_sunday.sum()),
        "oct2026_avg_weekday": float(
            r[(r.month_beginning == "2026-10-01") & (r.route.isin(bus_ids))].avg_weekday_rides.astype(float).sum()
        ),
        "oct2019_avg_weekday": float(
            r[(r.month_beginning == "2019-10-01") & (r.route.isin(bus_ids))].avg_weekday_rides.astype(float).sum()
        ),
        "annual_weekday_rides_by_year": {
            str(y): float(g[g.daytype == "W"].rides.sum()) for y, g in d.groupby("year")
        },
    }
    system_daily.to_parquet(PROCESSED / "system_daily_rides.parquet", index=False)

    # Latest 12-month route trend for biggest routes (for reporting).
    agg_sorted = agg.sort_values("avg_weekday", ascending=False)
    summary["top10_routes"] = agg_sorted.head(10)[[
        "route", "route_name", "avg_weekday", "avg_saturday", "avg_sunday"
    ]].to_dict("records")
    return agg, summary


def build_equity_and_zones() -> pd.DataFrame:
    """Attach Chicago ACS equity indicators and population to zones."""
    zones = pd.read_parquet(PROCESSED / "zones_basic.parquet")
    acs = pd.read_csv(RAW / "acs_ca.csv")
    acs = acs.rename(columns={"community_area": "community"})
    acs["community"] = acs.community.str.strip().str.upper()
    acs["zone_id"] = "CA_" + acs.community
    num_cols = [c for c in acs.columns if c not in ("community", "record_id", "zone_id", "acs_year")]
    for c in num_cols:
        acs[c] = pd.to_numeric(acs[c], errors="coerce").fillna(0)
    inc_cols = ["under_25_000", "_25_000_to_49_999", "_50_000_to_74_999", "_75_000_to_125_000", "_125_000"]
    acs["households"] = acs[inc_cols].sum(axis=1)
    acs["low_income_share"] = (acs["under_25_000"] + acs["_25_000_to_49_999"]) / acs.households.replace(0, np.nan)
    acs["high_income_share"] = acs["_125_000"] / acs.households.replace(0, np.nan)
    acs["nonwhite_share"] = 1 - acs["white_not_hispanic_or_latino"] / acs.total_population.replace(0, np.nan)
    acs["black_share"] = acs["black_or_african_american"] / acs.total_population.replace(0, np.nan)
    acs["hispanic_share"] = acs["hispanic_or_latino"] / acs.total_population.replace(0, np.nan)
    acs["white_share"] = acs["white_not_hispanic_or_latino"] / acs.total_population.replace(0, np.nan)
    # Approximate median household income bracket via linear interpolation of cumulative shares.
    def approx_median_income(row: pd.Series) -> float:
        edges = [0, 25000, 50000, 75000, 125000, 250000]
        shares = row[inc_cols].to_numpy(dtype=float)
        total = shares.sum()
        if total <= 0:
            return np.nan
        cum = np.cumsum(shares) / total
        idx = int(np.searchsorted(cum, 0.5))
        idx = min(idx, len(shares) - 1)
        prev_cum = cum[idx - 1] if idx > 0 else 0.0
        frac = (0.5 - prev_cum) / max((cum[idx] - prev_cum), 1e-9)
        return float(edges[idx] + frac * (edges[idx + 1] - edges[idx]))

    acs["median_household_income_approx"] = acs.apply(approx_median_income, axis=1)

    ca_geo = gpd.read_file(RAW / "community_areas.geojson").to_crs(32616)
    ca_geo["area_km2"] = ca_geo.geometry.area / 1e6
    ca_geo["community"] = ca_geo.community.str.strip().str.upper()
    area_lookup = ca_geo.set_index("community").area_km2.to_dict()
    acs["area_km2"] = acs.community.map(area_lookup)
    acs["population_density"] = acs.total_population / acs.area_km2

    keep = [
        "zone_id",
        "community",
        "acs_year",
        "total_population",
        "households",
        "low_income_share",
        "high_income_share",
        "median_household_income_approx",
        "nonwhite_share",
        "black_share",
        "hispanic_share",
        "white_share",
        "area_km2",
        "population_density",
    ]
    eq = acs[keep].copy()
    zones = zones.merge(eq, on="zone_id", how="left")
    zones.to_parquet(PROCESSED / "zones.parquet", index=False)
    eq.to_parquet(PROCESSED / "equity_ca.parquet", index=False)
    return zones


def build_zone_targets(route_ridership: pd.DataFrame) -> pd.DataFrame:
    """Estimate current zone-level bus boardings/alightings from 2012 stop usage.

    2012 stop boardings/alightings are distributed among the current routes
    serving each stop in proportion to current route ridership, then scaled to
    each route's trailing-12-month average weekday ridership. Routes introduced
    after 2012 are distributed across their zones using scheduled service.
    """
    b = pd.read_csv(RAW / "bus_stop_boardings_2012.csv", dtype={"stop_id": str})
    stops_zones = pd.read_parquet(PROCESSED / "stops_zones.parquet")[["stop_id", "zone_id"]]
    b = b.merge(stops_zones, on="stop_id", how="inner")
    rid = route_ridership.set_index("route")["avg_weekday"].to_dict()
    route_list = set(rid)
    rz = pd.read_parquet(PROCESSED / "route_zone_frequency.parquet")
    rz["route_id"] = rz.route_id.astype(str)
    fallback = (
        rz.groupby(["route_id", "zone_id"]).trips_serving.sum().reset_index()
    )
    fallback["share"] = fallback.trips_serving / fallback.groupby("route_id").trips_serving.transform("sum")

    def make_target(col: str) -> pd.Series:
        rows = []
        for _, row in b.iterrows():
            routes = [r.strip() for r in str(row.routes).split(",") if r.strip() in route_list]
            if not routes:
                continue
            val = float(row[col])
            if val <= 0:
                continue
            w = np.array([max(rid[r], 1.0) for r in routes], dtype=float)
            w = w / w.sum()
            for r, share in zip(routes, w):
                rows.append((r, row.zone_id, val * share))
        df = pd.DataFrame(rows, columns=["route", "zone_id", "val"])
        z = df.groupby(["route", "zone_id"], as_index=False).val.sum()
        z["share"] = z.val / z.groupby("route").val.transform("sum")
        z["target"] = z.share * z.route.map(rid)
        out = z.groupby("zone_id").target.sum()
        covered = set(z.route.unique())
        missing = [r for r in rid if r not in covered]
        for r in missing:
            fb = fallback[fallback.route_id == r]
            if len(fb):
                out = out.add(fb.set_index("zone_id").share * rid[r], fill_value=0.0)
        return out

    tb = make_target("boardings")
    ta = make_target("alightings")
    zones = pd.read_parquet(PROCESSED / "zones_basic.parquet")
    out = pd.DataFrame({"zone_id": zones.zone_id})
    out["boardings_target"] = out.zone_id.map(tb).fillna(0.0)
    out["alightings_target"] = out.zone_id.map(ta).fillna(0.0)
    out.to_parquet(PROCESSED / "zone_targets.parquet", index=False)
    return out


def build_lodes_od(zones: pd.DataFrame) -> dict:
    """Aggregate LODES 2024 Illinois commute flows to CTA zones."""
    tracts = gpd.read_file(RAW / "il_tracts_2024.zip").to_crs(4326)
    ca = gpd.read_file(RAW / "community_areas.geojson").to_crs(4326)
    places = gpd.read_file(RAW / "il_places_2024.zip").to_crs(4326)
    stops = pd.read_parquet(PROCESSED / "stops_zones.parquet")
    stops_gdf = gpd.GeoDataFrame(
        stops.assign(zone_id=stops.zone_id),
        geometry=gpd.points_from_xy(stops.stop_lon, stops.stop_lat),
        crs=4326,
    ).to_crs(32616)
    # tract representative points
    tr_pts = tracts[["GEOID", "geometry"]].copy()
    tr_pts["geometry"] = tracts.geometry.representative_point()
    tr_gdf = gpd.GeoDataFrame(tr_pts, geometry="geometry", crs=4326)
    # 1) Chicago CAs
    j_ca = gpd.sjoin(tr_gdf, ca[["community", "geometry"]], how="left", predicate="within")
    j_ca["zone_id"] = np.where(j_ca.community.notna(), "CA_" + j_ca.community.str.strip().str.upper(), None)
    # 2) Suburban places (only places that have stops, plus build Other suburbs buffer)
    suburban_places = sorted(
        stops.loc[stops.zone_id.str.startswith("SUB_"), "zone_id"].unique()
    )
    j_pl = gpd.sjoin(
        tr_gdf[j_ca.zone_id.isna()].to_crs(32616),
        places[["NAME", "geometry"]].to_crs(32616),
        how="left",
        predicate="within",
    )
    j_pl["zone_candidate"] = np.where(
        j_pl.NAME.notna(), "SUB_" + j_pl.NAME.str.upper(), None
    )
    j_pl.loc[~j_pl.zone_candidate.isin(suburban_places), "zone_candidate"] = None
    # 3) Remaining non-Chicago tracts within 2 km of a CTA bus stop -> Other suburbs
    out_tracts = tr_gdf.loc[j_ca.zone_id.isna(), ["GEOID", "geometry"]].to_crs(32616)
    joined_out = j_pl.set_index("GEOID")["zone_candidate"]
    still = out_tracts[~out_tracts.GEOID.isin(joined_out.dropna().index)].copy()
    other_zone = "SUB_OTHER SUBURBS"
    still_near = gpd.sjoin_nearest(
        still, stops_gdf[["geometry"]].assign(_s=1), how="left", max_distance=2000
    )
    near_ids = set(still_near.loc[still_near._s == 1, "GEOID"])
    zone_map = {}
    for _, r in j_ca.iterrows():
        if pd.notna(r.zone_id):
            zone_map[r.GEOID] = r.zone_id
    for geoid, z in joined_out.dropna().items():
        zone_map[geoid] = z
    for geoid in near_ids:
        zone_map[geoid] = other_zone
    # ensure Other suburbs exists in zones/basic if used
    if other_zone in set(zone_map.values()) and other_zone not in set(zones.zone_id):
        zones = pd.concat(
            [
                zones,
                pd.DataFrame(
                    [
                        {
                            "zone_id": other_zone,
                            "zone_name": "Other suburbs",
                            "zone_type": "suburb",
                            "sub_place": "Other suburbs",
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )
    tr_map = pd.DataFrame({"tract": zone_map.keys(), "zone_id": zone_map.values()})
    # save tract map for reference
    tr_map.to_parquet(PROCESSED / "tract_zones.parquet", index=False)

    usecols = ["w_geocode", "h_geocode", "S000"]
    lodes = pd.read_csv(RAW / "il_od_main_JT00_2024.csv.gz", usecols=usecols, dtype={"w_geocode": str, "h_geocode": str})
    lodes["w_tract"] = lodes.w_geocode.str[:11]
    lodes["h_tract"] = lodes.h_geocode.str[:11]
    lodes = lodes.merge(tr_map.rename(columns={"tract": "w_tract", "zone_id": "work_zone"}), on="w_tract", how="inner")
    lodes = lodes.merge(tr_map.rename(columns={"tract": "h_tract", "zone_id": "home_zone"}), on="h_tract", how="inner")
    od = (
        lodes.groupby(["home_zone", "work_zone"], as_index=False)["S000"]
        .sum()
        .rename(columns={"S000": "commute_trips"})
    )
    od.to_parquet(PROCESSED / "od_commute_zones.parquet", index=False)
    zones.to_parquet(PROCESSED / "zones.parquet", index=False)
    summary = {
        "zones": int(len(zones)),
        "zones_with_od": int(len(set(od.home_zone) | set(od.work_zone))),
        "lodes_in_zone_trips": int(od.commute_trips.sum()),
        "od_pairs_nonzero": int(len(od)),
        "home_zone_jobs_residents_top": od.groupby("home_zone").commute_trips.sum().sort_values(ascending=False).head(10).round(0).to_dict(),
        "work_zone_jobs_top": od.groupby("work_zone").commute_trips.sum().sort_values(ascending=False).head(10).round(0).to_dict(),
    }
    return summary


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    routes, trips, stops = load_base_gtfs()
    gtfs_summary = build_gtfs_metrics(routes, trips, stops)
    ridership, ridership_summary = build_ridership()
    build_zone_targets(ridership)
    zones = build_equity_and_zones()
    od_summary = build_lodes_od(zones)
    out = {
        "cta_facts_2026": CTA_FACTS_2026,
        "ntd_2025_bus": NTD_2025_BUS,
        "gtfs": gtfs_summary,
        "ridership": ridership_summary,
        "lodes": od_summary,
        "periods": {n: {"minutes": PERIOD_MINUTES[n], "demand_share": PERIOD_DEMAND_SHARE[n]} for n in PERIOD_NAMES},
    }
    with open(PROCESSED / "build_summary.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(json.dumps(out["gtfs"], indent=2, default=str))
    print(json.dumps(out["ridership"], indent=2, default=str)[:1200])
    print(json.dumps(out["lodes"], indent=2, default=str)[:1500])


if __name__ == "__main__":
    main()
