"""Zone-based frequency-assignment digital twin of the CTA bus system.

The model combines:
- GTFS-derived route/zone network, scheduled runtimes, and frequencies.
- LODES 2024 commute OD flows between 77 Chicago community areas and 28
  suburban municipality zones.
- CTA route ridership calibration (trailing 12-month average weekday).
- Logit route/transfer choice on a zone-route graph, with calibrated
  route-specific utility offsets so baseline route boardings match observed
  CTA route ridership.
- An OD-level demand response calibrated so a uniform 1% frequency increase
  raises ridership by TARGET_FREQUENCY_ELASTICITY percent (0.45).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from common import (
    ACCESS_WALK_MIN,
    BUS_CAPACITY,
    COMMUTE_DISTANCE_DECAY_PER_KM,
    COMMUTE_SHARE_BY_PERIOD,
    EGRESS_WALK_MIN,
    FLEET_SIZE,
    LOGIT_THETA,
    NONWORK_GRAVITY_SCALE_KM,
    PERIOD_DEMAND_SHARE,
    PERIOD_MINUTES,
    PERIOD_NAMES,
    PROCESSED,
    RELIABILITY_FACTOR,
    TARGET_FREQUENCY_ELASTICITY,
    TRANSFER_PENALTY_MIN,
    WAIT_TIME_WEIGHT,
)

# Fixed generalized-minute boarding friction (keeps all edge costs positive and
# acts as a boarding/transfer aversion term; biases can then be negative).
BOARDING_COST_MIN = 10.0
ALIGHT_COST_MIN = 0.1
INF_COST = 1e6
BIAS_MIN = -10.0
BIAS_MAX = 30.0


@dataclass
class GraphStruct:
    period: str
    n_nodes: int
    n_edges: int
    u: np.ndarray
    v: np.ndarray
    edge_type: np.ndarray
    route_idx: np.ndarray
    zone_idx: np.ndarray
    factor_row: np.ndarray
    factor_col: np.ndarray
    headway_base: np.ndarray  # only meaningful on boarding edges
    runtime_min: np.ndarray  # only meaningful on in-vehicle edges
    fixed_cost: np.ndarray
    board_mask: np.ndarray
    origin_board_mask: np.ndarray
    transfer_board_mask: np.ndarray
    alight_mask: np.ndarray
    ivt_mask: np.ndarray
    egress_mask: np.ndarray
    # sorted by source node for flow propagation
    sorted_edge_idx: np.ndarray
    src_sorted: np.ndarray
    dst_sorted: np.ndarray
    indptr: np.ndarray
    O_nodes: np.ndarray
    Z_nodes: np.ndarray
    D_nodes: np.ndarray


@dataclass
class SimResult:
    name: str
    factors: np.ndarray  # (n_routes, n_periods)
    biases: np.ndarray
    route_boardings: np.ndarray
    route_boardings_period: np.ndarray  # (n_routes, n_periods)
    zone_boardings: np.ndarray
    zone_boardings_period: np.ndarray  # (n_zones, n_periods)
    zone_route_boardings: np.ndarray  # (n_zones, n_routes)
    route_passenger_min: np.ndarray
    route_load_factor: np.ndarray  # (n_routes, n_periods) maybe aggregated
    metrics: dict[str, Any]
    C_od: np.ndarray  # (n_periods, n_zones, n_zones) generalized cost
    arrived_trips: np.ndarray | None = None


class TransitModel:
    def __init__(self) -> None:
        self.zones = pd.read_parquet(PROCESSED / "zones.parquet")
        self.zone_ids = list(self.zones.zone_id)
        self.zone_idx = {z: i for i, z in enumerate(self.zone_ids)}
        self.nz = len(self.zone_ids)

        self.ridership = pd.read_parquet(PROCESSED / "route_ridership.parquet")
        self.route_ids = sorted(self.ridership.route.astype(str).tolist())
        self.route_idx = {r: i for i, r in enumerate(self.route_ids)}
        self.nr = len(self.route_ids)
        self.targets = (
            self.ridership.set_index("route").loc[self.route_ids, "avg_weekday"].to_numpy(dtype=float)
        )
        self.route_names = (
            self.ridership.set_index("route").loc[self.route_ids, "route_name"].to_dict()
        )
        self.periods = PERIOD_NAMES
        self.np = len(self.periods)
        self.period_idx = {p: i for i, p in enumerate(self.periods)}

        self._baseline_boardings: float = float("nan")
        self._baseline_hours: float = float("nan")
        self._load_supply()
        self._load_od()
        self._build_graphs()
        self._load_route_context()

    # ---------- data loading ----------
    def _load_supply(self) -> None:
        rpf = pd.read_parquet(PROCESSED / "route_period_freq.parquet")
        rpf["route_id"] = rpf.route_id.astype(str)
        rpf["direction_id"] = rpf.direction_id.astype(str)
        rpf["period"] = rpf.period.astype(str)
        rpf = rpf[rpf.route_id.isin(self.route_idx)].copy()
        rpf["r"] = rpf.route_id.map(self.route_idx)
        rpf["p"] = rpf.period.map(self.period_idx)
        self.base_service_hours = np.zeros((self.nr, self.np))
        self.base_trips = np.zeros((self.nr, self.np))
        for (r, p), g in rpf.groupby(["r", "p"]):
            self.base_service_hours[int(r), int(p)] = g.service_hours.sum()
            self.base_trips[int(r), int(p)] = g.trips.sum()
        period_h = np.array([PERIOD_MINUTES[p] for p in self.periods], dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            # Characteristic per-direction headway (total trips both directions):
            # headway = period_minutes / (trips_total / 2) = 2 * period_minutes / trips_total.
            self.base_headway = np.where(
                self.base_trips > 0, 2.0 * period_h[None, :] / self.base_trips, np.inf
            )
        self.period_hours = period_h

        rz = pd.read_parquet(PROCESSED / "route_zone_frequency.parquet")
        rz["route_id"] = rz.route_id.astype(str)
        rz["direction_id"] = rz.direction_id.astype(str)
        rz["period"] = rz.period.astype(str)
        rz = rz[rz.route_id.isin(self.route_idx)].copy()
        rz["r"] = rz.route_id.map(self.route_idx)
        rz["p"] = rz.period.map(self.period_idx)
        rz["z"] = rz.zone_id.map(self.zone_idx)
        rz = rz.dropna(subset=["z"])
        rz["z"] = rz.z.astype(int)
        self.rz_base = rz.reset_index(drop=True)

        rt = pd.read_parquet(PROCESSED / "route_zone_runtime.parquet")
        rt["route_id"] = rt.route_id.astype(str)
        rt["direction_id"] = rt.direction_id.astype(str)
        rt = rt[rt.route_id.isin(self.route_idx)].copy()
        rt = rt[rt.zone_from.isin(self.zone_idx) & rt.zone_to.isin(self.zone_idx)].copy()
        rt["r"] = rt.route_id.map(self.route_idx)
        rt["z_from"] = rt.zone_from.map(self.zone_idx)
        rt["z_to"] = rt.zone_to.map(self.zone_idx)
        self.rt_base = rt.reset_index(drop=True)

    def _load_od(self) -> None:
        od = pd.read_parquet(PROCESSED / "od_commute_zones.parquet")
        mat = np.zeros((self.nz, self.nz), dtype=float)
        for _, row in od.iterrows():
            hz = self.zone_idx.get(row.home_zone)
            wz = self.zone_idx.get(row.work_zone)
            if hz is not None and wz is not None:
                mat[hz, wz] += float(row.commute_trips)
        self.od_home_work = mat
        # Zone centroids from the mean of constituent bus stops, used only for
        # the local non-work gravity decay and commute-local-share weighting.
        stops = pd.read_parquet(PROCESSED / "stops_zones.parquet")
        cen = stops.groupby("zone_id")[["stop_lat", "stop_lon"]].mean().reindex(self.zone_ids)
        lat = np.radians(cen.stop_lat.to_numpy())
        lon = np.radians(cen.stop_lon.to_numpy())
        dlat = lat[:, None] - lat[None, :]
        dlon = lon[:, None] - lon[None, :]
        self.zone_dist_km = 2 * 6371.0 * np.arcsin(
            np.sqrt(
                np.sin(dlat / 2) ** 2
                + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
            )
        )
        # Current zone-level boarding/alighting targets estimated from 2012
        # stop usage scaled to 2026 route ridership. These capture transit
        # propensity (car ownership, income, density) that raw LODES lacks.
        zt = pd.read_parquet(PROCESSED / "zone_targets.parquet").set_index("zone_id").reindex(self.zone_ids)
        tb = zt.boardings_target.fillna(0).to_numpy(dtype=float)
        ta = zt.alightings_target.fillna(0).to_numpy(dtype=float)
        tb = tb / tb.sum()
        ta = ta / ta.sum()
        self.zone_boardings_target_share = tb
        self.zone_alightings_target_share = ta
        lodes_row = mat.sum(axis=1) / mat.sum()
        lodes_col = mat.sum(axis=0) / mat.sum()
        # Transit-propensity reweighting of LODES commute flows.
        row_factor = np.clip(tb / np.maximum(lodes_row, 1e-6), 0.2, 5.0)
        col_factor = np.clip(ta / np.maximum(lodes_col, 1e-6), 0.2, 5.0)
        commute = (
            mat
            * row_factor[:, None]
            * col_factor[None, :]
            * np.exp(-COMMUTE_DISTANCE_DECAY_PER_KM * self.zone_dist_km)
        )
        self.od_commute_weighted = commute
        # Local non-work gravity component, doubly constrained to observed
        # boarding and (smoothed) alighting spatial margins.
        attraction = 0.5 * (tb + ta)
        attraction = attraction / attraction.sum()
        seed = (tb[:, None] * attraction[None, :]) * np.exp(
            -self.zone_dist_km / NONWORK_GRAVITY_SCALE_KM
        )
        nonwork = seed.copy()
        for _ in range(30):
            rs = nonwork.sum(axis=1)
            nonwork *= np.divide(tb, rs, out=np.zeros_like(tb), where=rs > 0)[:, None]
            cs = nonwork.sum(axis=0)
            nonwork *= np.divide(attraction, cs, out=np.zeros_like(attraction), where=cs > 0)[None, :]
        self.od_nonwork = nonwork / nonwork.sum()
        commute_norm = commute / commute.sum()
        commute_sym = 0.5 * (commute_norm + commute_norm.T)
        # Orientation: LODES rows = home zone, cols = workplace zone.
        self.period_od_raw: list[np.ndarray] = []
        for pname in self.periods:
            wc = COMMUTE_SHARE_BY_PERIOD[pname]
            if pname == "am_peak":
                cm = commute_norm
            elif pname == "pm_peak":
                cm = commute_norm.T
            else:
                cm = commute_sym
            m = wc * cm + (1.0 - wc) * self.od_nonwork
            self.period_od_raw.append(m / m.sum())
        # Normalize each period to sum 1; period share applied in simulation.
        self.period_share = np.array([PERIOD_DEMAND_SHARE[p] for p in self.periods])

    def _build_graphs(self) -> None:
        self.graphs: list[GraphStruct] = []
        for p_i, period in enumerate(self.periods):
            nodes: dict[tuple[int, str, int], int] = {}
            rzp = self.rz_base[self.rz_base.p == p_i].reset_index(drop=True)
            for j, row in rzp.iterrows():
                nodes[(int(row.r), str(row.direction_id), int(row.z))] = j
            n_rz = len(rzp)
            O_nodes = np.arange(self.nz)
            Z_nodes = self.nz + np.arange(self.nz)
            D_nodes = 2 * self.nz + np.arange(self.nz)
            offset = 3 * self.nz

            edges: list[tuple] = []
            # (u, v, edge_type, route_idx, zone_idx, factor_row, factor_col, headway, runtime, fixed)
            for j, row in rzp.iterrows():
                rnode = offset + j
                r = int(row.r)
                z = int(row.z)
                hw = float(row.headway_min)
                # origin board
                edges.append(
                    (
                        int(O_nodes[z]),
                        rnode,
                        0,
                        r,
                        z,
                        r,
                        p_i,
                        hw,
                        np.nan,
                        ACCESS_WALK_MIN + BOARDING_COST_MIN,
                    )
                )
                # transfer board
                edges.append(
                    (
                        int(Z_nodes[z]),
                        rnode,
                        1,
                        r,
                        z,
                        r,
                        p_i,
                        hw,
                        np.nan,
                        TRANSFER_PENALTY_MIN + BOARDING_COST_MIN,
                    )
                )
                # alight
                edges.append((rnode, int(Z_nodes[z]), 2, r, z, -1, -1, np.nan, np.nan, ALIGHT_COST_MIN))
            # egress
            for z in range(self.nz):
                edges.append((int(Z_nodes[z]), int(D_nodes[z]), 4, -1, z, -1, -1, np.nan, np.nan, EGRESS_WALK_MIN))
            # in-vehicle route-zone edges (only routes present in this period)
            rtp = self.rt_base[self.rt_base.r.isin(rzp.r.unique())]
            for _, row in rtp.iterrows():
                key_from = (int(row.r), str(row.direction_id), int(row.z_from))
                key_to = (int(row.r), str(row.direction_id), int(row.z_to))
                if key_from in nodes and key_to in nodes:
                    u = offset + nodes[key_from]
                    v = offset + nodes[key_to]
                    edges.append(
                        (
                            int(u),
                            int(v),
                            3,
                            int(row.r),
                            -1,
                            -1,
                            -1,
                            np.nan,
                            float(row.runtime_min_median),
                            float(row.runtime_min_median),
                        )
                    )

            arr = pd.DataFrame(
                edges,
                columns=[
                    "u",
                    "v",
                    "edge_type",
                    "route_idx",
                    "zone_idx",
                    "factor_row",
                    "factor_col",
                    "headway_base",
                    "runtime_min",
                    "fixed_cost",
                ],
            )
            # sort by source node for propagation
            order = np.argsort(arr.u.to_numpy(), kind="stable")
            src_sorted = arr.u.to_numpy()[order]
            dst_sorted = arr.v.to_numpy()[order]
            indptr = np.searchsorted(src_sorted, np.arange(3 * self.nz + n_rz + 1))
            edge_type = arr.edge_type.to_numpy()
            n_nodes = 3 * self.nz + n_rz
            gs = GraphStruct(
                period=period,
                n_nodes=n_nodes,
                n_edges=len(arr),
                u=arr.u.to_numpy(),
                v=arr.v.to_numpy(),
                edge_type=edge_type,
                route_idx=arr.route_idx.to_numpy(),
                zone_idx=arr.zone_idx.to_numpy(),
                factor_row=arr.factor_row.to_numpy().astype(int),
                factor_col=arr.factor_col.to_numpy().astype(int),
                headway_base=arr.headway_base.fillna(0).to_numpy(),
                runtime_min=arr.runtime_min.fillna(0).to_numpy(),
                fixed_cost=arr.fixed_cost.to_numpy(),
                board_mask=(edge_type == 0) | (edge_type == 1),
                origin_board_mask=edge_type == 0,
                transfer_board_mask=edge_type == 1,
                alight_mask=edge_type == 2,
                ivt_mask=edge_type == 3,
                egress_mask=edge_type == 4,
                sorted_edge_idx=order,
                src_sorted=src_sorted,
                dst_sorted=dst_sorted,
                indptr=indptr,
                O_nodes=O_nodes,
                Z_nodes=Z_nodes,
                D_nodes=D_nodes,
            )
            self.graphs.append(gs)

    def _load_route_context(self) -> None:
        rd = pd.read_parquet(PROCESSED / "route_day_summary.parquet")
        wd = rd[rd.day_type == "weekday"].set_index("route_id")
        self.route_mean_trip_min = wd.mean_trip_min.reindex(self.route_ids).to_numpy(dtype=float)
        self.route_speed_mph = wd.revenue_speed_mph.reindex(self.route_ids).to_numpy(dtype=float)
        self.route_base_hours = wd.revenue_hours.reindex(self.route_ids).to_numpy(dtype=float)
        with open(PROCESSED / "build_summary.json") as f:
            build = json.load(f)
        self.gtfs_peak_blocks = float(build["gtfs"]["stop_metrics"]["gtfs_weekday_peak_blocks"])
        self.gtfs_peak_trips = float(build["gtfs"]["stop_metrics"]["gtfs_weekday_peak_trips"])

    # ---------- cost construction and distances ----------
    def edge_costs(
        self,
        gs: GraphStruct,
        factors: np.ndarray,
        biases: np.ndarray,
        runtime_factors: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return edge costs, boarding actual waits, and effective runtimes."""
        cost = gs.fixed_cost.copy()
        runtime_eff = gs.runtime_min.copy()
        if runtime_factors is not None:
            ivm = gs.ivt_mask
            scale = runtime_factors[gs.route_idx[ivm]]
            cost[ivm] = gs.fixed_cost[ivm] * scale
            runtime_eff[ivm] = gs.runtime_min[ivm] * scale
        actual_wait = np.zeros(gs.n_edges)
        bm = gs.board_mask
        if bm.any():
            fr = factors[gs.factor_row[bm], gs.factor_col[bm]]
            hb = gs.headway_base[bm]
            with np.errstate(divide="ignore", invalid="ignore"):
                h_new = np.where(fr > 1e-9, hb / fr, INF_COST)
            h_new = np.minimum(h_new, INF_COST)
            aw = 0.5 * RELIABILITY_FACTOR * h_new
            wg = WAIT_TIME_WEIGHT * aw
            cost[bm] = gs.fixed_cost[bm] + wg + biases[gs.route_idx[bm]]
            # Disabled edge costs are pushed above any plausible path cost.
            disabled = fr <= 1e-9
            if disabled.any():
                cost[np.where(bm)[0][disabled]] = INF_COST
            cost[bm] = np.maximum(cost[bm], ALIGHT_COST_MIN)
            actual_wait[bm] = aw
        return cost, actual_wait, runtime_eff

    def distances(
        self,
        factors: np.ndarray,
        biases: np.ndarray,
        runtime_factors: np.ndarray | None = None,
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        costs_list, dists_list, wait_list, runtime_list = [], [], [], []
        for gs in self.graphs:
            cost, aw, rt_eff = self.edge_costs(gs, factors, biases, runtime_factors)
            graph = csr_matrix((cost, (gs.u, gs.v)), shape=(gs.n_nodes, gs.n_nodes))
            rev = graph.T.tocsr()
            # rows correspond to D_nodes in order, i.e. destination zone index
            dmat = dijkstra(rev, directed=True, indices=gs.D_nodes)
            costs_list.append(cost)
            dists_list.append(dmat)
            wait_list.append(aw)
            runtime_list.append(rt_eff)
        return costs_list, dists_list, wait_list, runtime_list

    def cost_matrix_from_dists(self, dists_list: list[np.ndarray]) -> np.ndarray:
        """Od generalized cost from origin zone o to destination zone d."""
        out = np.empty((self.np, self.nz, self.nz), dtype=float)
        for p_i, gs in enumerate(self.graphs):
            d = dists_list[p_i]  # (nz destinations, n_nodes)
            out[p_i] = d[:, gs.O_nodes]  # [dest, origin]
            # transpose to [origin, dest]
            out[p_i] = out[p_i].T
        return out

    def _propagate(
        self,
        gs: GraphStruct,
        cost: np.ndarray,
        actual_wait: np.ndarray,
        runtime_eff: np.ndarray,
        dist_mat: np.ndarray,
        demand_matrix: np.ndarray,
    ) -> dict[str, Any]:
        """Logit stochastic assignment for one period via destination-wise DAG flow."""
        theta = LOGIT_THETA
        N = gs.n_nodes
        E = gs.n_edges
        order_edges = gs.sorted_edge_idx
        src_sorted = gs.src_sorted
        dst_sorted = gs.dst_sorted
        indptr = gs.indptr
        cost_sorted = cost[order_edges]
        active_edge_sorted = (cost_sorted < INF_COST * 0.5) & np.isfinite(cost_sorted)
        edge_flow = np.zeros(E)
        arrived = np.zeros(self.nz)

        for d_zone in range(self.nz):
            demand_vec = demand_matrix[:, d_zone]
            if demand_vec.sum() <= 0:
                continue
            dist = dist_mat[d_zone]
            du = dist[src_sorted]
            dv = dist[dst_sorted]
            allowed = active_edge_sorted & np.isfinite(du) & np.isfinite(dv) & (du > dv + 1e-9)
            excess = np.full(E, 1e6)
            if allowed.any():
                excess[allowed] = np.maximum(
                    cost_sorted[allowed] + dv[allowed] - du[allowed], 0.0
                )
            w = np.zeros(E)
            ok = allowed & (excess < 300.0)
            w[ok] = np.exp(-theta * excess[ok])
            node_wsum = np.bincount(src_sorted, weights=w, minlength=N)
            F = np.zeros(N)
            F[gs.O_nodes] = demand_vec
            # process nodes by decreasing distance-to-destination (topological order)
            order_nodes = np.argsort(-dist, kind="stable")
            for i in order_nodes:
                fi = F[i]
                if fi <= 0:
                    continue
                start, end = indptr[i], indptr[i + 1]
                if start == end:
                    continue
                eidx = order_edges[start:end]
                ws = w[start:end]
                tot = node_wsum[i]
                if tot <= 0:
                    continue
                probs = ws / tot
                contrib = fi * probs
                edge_flow[eidx] += contrib
                # destinations of these edges are strictly closer to destination
                nz_mask = contrib > 0
                if nz_mask.any():
                    F[dst_sorted[start:end][nz_mask]] += contrib[nz_mask]
            arrived[d_zone] = F[gs.D_nodes[d_zone]]

        # Aggregate metrics
        bm = gs.board_mask
        ibm = gs.origin_board_mask
        tbm = gs.transfer_board_mask
        ivm = gs.ivt_mask
        egm = gs.egress_mask
        board_flow = edge_flow[bm]
        route_boardings_p = np.bincount(
            gs.route_idx[bm], weights=board_flow, minlength=self.nr
        )
        zone_boardings_p = np.bincount(
            gs.zone_idx[bm], weights=board_flow, minlength=self.nz
        )
        route_pass_min_p = np.bincount(
            gs.route_idx[ivm],
            weights=edge_flow[ivm] * runtime_eff[ivm],
            minlength=self.nr,
        )
        total_boardings = float(board_flow.sum())
        linked = float(edge_flow[egm].sum())
        transfers = float(edge_flow[tbm].sum())
        origin_boards = float(edge_flow[ibm].sum())
        ivt_min = float((edge_flow[ivm] * runtime_eff[ivm]).sum())
        wait_min = float((board_flow * actual_wait[bm]).sum())
        walk_min = (
            origin_boards * ACCESS_WALK_MIN
            + linked * EGRESS_WALK_MIN
            + transfers * TRANSFER_PENALTY_MIN
        )
        gen_cost = float((edge_flow * cost).sum())
        return {
            "route_boardings": route_boardings_p,
            "zone_boardings": zone_boardings_p,
            "route_pass_min": route_pass_min_p,
            "linked_trips": linked,
            "arrived": arrived,
            "total_boardings": total_boardings,
            "transfers": transfers,
            "origin_boards": origin_boards,
            "ivt_min": ivt_min,
            "wait_min": wait_min,
            "walk_min": walk_min,
            "gen_cost": gen_cost,
            "edge_flow": edge_flow,
        }

    # ---------- full simulation ----------
    def simulate(
        self,
        factors: np.ndarray | None = None,
        biases: np.ndarray | None = None,
        demand_scale: float = 1.0,
        od_multiplier: np.ndarray | None = None,
        name: str = "scenario",
        runtime_factors: np.ndarray | None = None,
    ) -> SimResult:
        if factors is None:
            factors = np.ones((self.nr, self.np))
        if biases is None:
            biases = np.zeros(self.nr)
        costs_list, dists_list, wait_list, runtime_list = self.distances(
            factors, biases, runtime_factors
        )
        C_od = self.cost_matrix_from_dists(dists_list)
        route_boardings = np.zeros(self.nr)
        route_boardings_period = np.zeros((self.nr, self.np))
        zone_boardings = np.zeros(self.nz)
        zone_boardings_period = np.zeros((self.nz, self.np))
        zone_route_boardings = np.zeros((self.nz, self.nr))
        route_pass_min = np.zeros((self.nr, self.np))
        totals = {
            "linked_trips": 0.0,
            "total_boardings": 0.0,
            "transfers": 0.0,
            "origin_boards": 0.0,
            "ivt_min": 0.0,
            "wait_min": 0.0,
            "walk_min": 0.0,
            "gen_cost": 0.0,
        }
        arrived_all = np.zeros(self.nz)
        for p_i, gs in enumerate(self.graphs):
            dm = self.period_od_raw[p_i] * self.period_share[p_i] * demand_scale
            if od_multiplier is not None:
                dm = dm * od_multiplier[p_i]
            out = self._propagate(
                gs,
                costs_list[p_i],
                wait_list[p_i],
                runtime_list[p_i],
                dists_list[p_i],
                dm,
            )
            route_boardings_period[:, p_i] = out["route_boardings"]
            zone_boardings_period[:, p_i] = out["zone_boardings"]
            route_pass_min[:, p_i] = out["route_pass_min"]
            route_boardings += out["route_boardings"]
            zone_boardings += out["zone_boardings"]
            flow = out["edge_flow"]
            bm = gs.board_mask
            np.add.at(
                zone_route_boardings,
                (gs.zone_idx[bm], gs.route_idx[bm]),
                flow[bm],
            )
            for k in totals:
                totals[k] += out[k]
            arrived_all += out["arrived"]
        linked = totals["linked_trips"]
        boardings = totals["total_boardings"]
        transferred = totals["transfers"]
        # Access/egress/transfer walk describes the linked-trip portion; total
        # walk minutes = access+egress per linked + transfer penalty per boarding transfer.
        journey_min = (
            totals["ivt_min"] + totals["wait_min"] + totals["walk_min"]
        )
        metrics: dict[str, Any] = {
            "linked_trips": linked,
            "boardings": boardings,
            "transfers": transferred,
            "transfer_rate": transferred / boardings if boardings > 0 else 0.0,
            "boardings_per_trip": boardings / linked if linked > 0 else 0.0,
            "avg_ivt_min": totals["ivt_min"] / linked if linked > 0 else 0.0,
            "avg_wait_min": totals["wait_min"] / linked if linked > 0 else 0.0,
            "avg_walk_transfer_min": totals["walk_min"] / linked if linked > 0 else 0.0,
            "avg_journey_min": journey_min / linked if linked > 0 else 0.0,
            "total_ivt_min": totals["ivt_min"],
            "total_wait_min": totals["wait_min"],
            "total_walk_transfer_min": totals["walk_min"],
            "total_gen_cost": totals["gen_cost"],
            "avg_gen_cost": totals["gen_cost"] / linked if linked > 0 else 0.0,
            "mean_wait_share_gen": (
                totals["wait_min"] * WAIT_TIME_WEIGHT / totals["gen_cost"]
                if totals["gen_cost"] > 0
                else 0.0
            ),
        }
        # Approximate passenger miles using route scheduled speed.
        route_speed = np.nan_to_num(self.route_speed_mph, nan=10.0)
        if runtime_factors is not None:
            route_speed = route_speed / runtime_factors
        route_pmiles = float(
            (route_pass_min * route_speed[:, None] / 60.0).sum()
        )
        metrics["passenger_miles"] = route_pmiles
        metrics["avg_trip_miles"] = route_pmiles / linked if linked > 0 else 0.0
        # Service hours and load factors (faster runtimes reduce vehicle-hours).
        rtf = np.ones(self.nr) if runtime_factors is None else runtime_factors
        service_hours_rp = self.base_service_hours * factors * rtf[:, None]
        service_hours_r = service_hours_rp.sum(axis=1)
        metrics["service_hours"] = float(service_hours_rp.sum())
        metrics["service_hours_peak"] = float(
            service_hours_rp[:, [self.period_idx["am_peak"], self.period_idx["pm_peak"]]].sum()
        )
        load_rp = np.divide(
            route_pass_min,
            service_hours_rp * 60.0 * BUS_CAPACITY,
            out=np.zeros_like(route_pass_min),
            where=(service_hours_rp > 0),
        )
        # Average route load factor over periods weighted by passenger minutes.
        route_load = np.divide(
            route_pass_min.sum(axis=1),
            service_hours_r * 60.0 * BUS_CAPACITY,
            out=np.zeros(self.nr),
            where=service_hours_r > 0,
        )
        metrics["mean_load_factor"] = (
            float((route_load * service_hours_r).sum() / service_hours_r.sum())
            if service_hours_r.sum() > 0
            else 0.0
        )
        metrics["max_route_load_factor"] = float(np.nanmax(route_load)) if self.nr else 0.0
        metrics["overcrowded_route_periods"] = int((load_rp > 0.85).sum())
        # Peak vehicle estimate from cycle-time formula, calibrated to GTFS peak blocks.
        peak_block = self.estimate_peak_vehicles(factors, runtime_factors)
        metrics["peak_blocks_est"] = peak_block
        metrics["fleet_spare"] = FLEET_SIZE - peak_block
        return SimResult(
            name=name,
            factors=factors.copy(),
            biases=biases.copy(),
            route_boardings=route_boardings,
            route_boardings_period=route_boardings_period,
            zone_boardings=zone_boardings,
            zone_boardings_period=zone_boardings_period,
            zone_route_boardings=zone_route_boardings,
            route_passenger_min=route_pass_min.sum(axis=1),
            route_load_factor=route_load,
            metrics=metrics,
            C_od=C_od,
            arrived_trips=arrived_all,
        )

    def peak_vehicle_coefficients(self) -> tuple[float, np.ndarray]:
        """Return calibration factor and per-(route, period) peak vehicle coefficients.

        Per-period implied peak vehicles for a schedule factor s is
        cal * sum_r coeff[r, p] * s[r, p], linear in frequency factors.
        """
        if not hasattr(self, "_peak_cal"):
            peak_cols = [self.period_idx["am_peak"], self.period_idx["pm_peak"]]
            implied = []
            for p in peak_cols:
                with np.errstate(divide="ignore", invalid="ignore"):
                    veh = np.where(
                        np.isfinite(self.base_headway[:, p]) & (self.base_headway[:, p] > 0),
                        2.0 * np.nan_to_num(self.route_mean_trip_min, nan=20.0)
                        / self.base_headway[:, p],
                        0.0,
                    )
                implied.append(veh.sum())
            self._peak_cal = (
                self.gtfs_peak_blocks / max(implied) if max(implied) > 0 else 1.0
            )
        with np.errstate(divide="ignore", invalid="ignore"):
            coeff = np.where(
                np.isfinite(self.base_headway) & (self.base_headway > 0),
                2.0 * np.nan_to_num(self.route_mean_trip_min, nan=20.0)[:, None]
                / self.base_headway,
                0.0,
            )
        return float(self._peak_cal), coeff

    def estimate_peak_vehicles(
        self, factors: np.ndarray, runtime_factors: np.ndarray | None = None
    ) -> float:
        """Peak scheduled vehicles using cycle-time scaling calibrated to GTFS blocks."""
        cal, coeff = self.peak_vehicle_coefficients()
        if runtime_factors is not None:
            coeff = coeff * runtime_factors[:, None]
        peak_cols = [self.period_idx["am_peak"], self.period_idx["pm_peak"]]
        implied_new = [float((coeff[:, p] * factors[:, p]).sum()) for p in peak_cols]
        return float(max(implied_new) * cal)

    # ---------- calibration ----------
    def calibrate(
        self,
        iterations: int = 30,
        damping: float = 0.6,
        verbose: bool = True,
    ) -> dict[str, Any]:
        biases = np.zeros(self.nr)
        factors = np.ones((self.nr, self.np))
        target_total = self.targets.sum()
        target_share = self.targets / target_total
        history = []
        result = None
        for it in range(iterations):
            result = self.simulate(factors, biases, demand_scale=1.0, name=f"calib_{it}")
            pred = result.route_boardings
            pred_total = pred.sum()
            pred_share = pred / pred_total if pred_total > 0 else pred
            # Total variation distance between predicted and observed route shares (0..1).
            wape = float(np.abs(pred_share - target_share).sum() / 2.0)
            corr = float(np.corrcoef(pred_share, target_share)[0, 1])
            history.append({"iteration": it, "wape_share": wape, "corr": corr})
            if verbose:
                print(f"calib it={it:02d} WAPE={wape:.3f} corr={corr:.4f}", flush=True)
            if wape < 0.03 and it >= 3:
                break
            ratio = (target_share + 1e-7) / (pred_share + 1e-7)
            delta = -damping * np.log(ratio) / LOGIT_THETA
            biases = np.clip(biases + delta, BIAS_MIN, BIAS_MAX)

        # Final baseline simulation with calibrated biases at unit demand scale.
        base_unit = self.simulate(factors, biases, demand_scale=1.0, name="baseline_unit")
        demand_scale = target_total / base_unit.metrics["boardings"]
        baseline = self.simulate(
            factors, biases, demand_scale=demand_scale, name="baseline"
        )
        # Calibrate demand elasticity to target aggregate frequency elasticity.
        C_base = baseline.C_od
        up = np.ones((self.nr, self.np)) * 1.10
        _, up_dists, _, _ = self.distances(up, biases)
        C_up = self.cost_matrix_from_dists(up_dists)
        weights = np.stack(
            [self.period_od_raw[p] * self.period_share[p] for p in range(self.np)]
        )
        finite = np.isfinite(C_base) & np.isfinite(C_up) & (C_base > 0) & (C_up > 0) & (weights > 0)
        mean_log_ratio = float(
            (weights[finite] * np.log(C_up[finite] / C_base[finite])).sum()
            / weights[finite].sum()
        )
        lnf = np.log(1.10)
        beta_cost = (
            TARGET_FREQUENCY_ELASTICITY * lnf / (-mean_log_ratio)
            if mean_log_ratio < 0
            else 0.0
        )
        # Correct for nonlinear/route-choice/two-leg effects so the realized
        # uniform-frequency elasticity equals the target.
        realized_elast = np.nan
        for _ in range(3):
            mult_up = self.demand_multiplier(C_up, C_base, beta_cost)
            up_eval = self.simulate(
                up,
                biases,
                demand_scale=demand_scale,
                od_multiplier=mult_up,
                name="elasticity_check_1.10",
            )
            realized_elast = (
                np.log(up_eval.metrics["boardings"] / baseline.metrics["boardings"]) / lnf
                if baseline.metrics["boardings"] > 0
                else np.nan
            )
            if not np.isfinite(realized_elast) or realized_elast <= 0:
                break
            if abs(realized_elast - TARGET_FREQUENCY_ELASTICITY) < 0.01:
                break
            beta_cost *= TARGET_FREQUENCY_ELASTICITY / realized_elast
        info = {
            "biases": biases,
            "demand_scale": demand_scale,
            "beta_cost": beta_cost,
            "baseline": baseline,
            "history": history,
            "C_base": C_base,
            "mean_log_cost_change_uniform_10pct": mean_log_ratio,
            "realized_uniform_frequency_elasticity": float(realized_elast),
        }
        return info

    @staticmethod
    def demand_multiplier(
        C_new: np.ndarray,
        C_base: np.ndarray,
        beta_cost: float,
        expense_cap: tuple[float, float] = (0.5, 2.0),
    ) -> np.ndarray:
        """Convert relative generalized-cost changes to demand multipliers."""
        ratio = np.ones_like(C_base)
        valid = np.isfinite(C_new) & np.isfinite(C_base) & (C_base > 0) & (C_new > 0)
        ratio[valid] = np.clip(C_new[valid] / C_base[valid], expense_cap[0], expense_cap[1])
        mult = np.power(ratio, -beta_cost)
        mult[~valid] = 0.0
        return mult

    def evaluate(
        self,
        factors: np.ndarray,
        calib: dict[str, Any],
        name: str = "scenario",
        beta_override: float | None = None,
        runtime_factors: np.ndarray | None = None,
    ) -> SimResult:
        biases = calib["biases"]
        demand_scale = calib["demand_scale"]
        beta_cost = calib["beta_cost"] if beta_override is None else beta_override
        # Compare scenario generalized costs against the calibrated baseline.
        _, dists_list, _, _ = self.distances(factors, biases, runtime_factors)
        C_new = self.cost_matrix_from_dists(dists_list)
        mult = self.demand_multiplier(C_new, calib["C_base"], beta_cost)
        return self.simulate(
            factors,
            biases,
            demand_scale=demand_scale,
            od_multiplier=mult,
            name=name,
            runtime_factors=runtime_factors,
        )

    def route_table(self, result: SimResult) -> pd.DataFrame:
        df = pd.DataFrame(
            {
                "route": self.route_ids,
                "route_name": [self.route_names[r] for r in self.route_ids],
                "observed_avg_weekday": self.targets,
                "sim_boardings": result.route_boardings,
                "sim_passenger_min": result.route_passenger_min,
                "load_factor": result.route_load_factor,
                "service_hours": (self.base_service_hours * result.factors).sum(axis=1),
            }
        )
        df["diff_pct"] = (df.sim_boardings / df.observed_avg_weekday - 1) * 100
        df["riders_per_service_hour"] = df.sim_boardings / df.service_hours.replace(0, np.nan)
        return df.sort_values("sim_boardings", ascending=False)
