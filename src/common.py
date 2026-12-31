"""Shared constants and paths for the CTA bus system analysis."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"

# Representative service dates (ordinary winter week, no holidays).
WEEKDAY_DATE = "20270113"
SATURDAY_DATE = "20270116"
SUNDAY_DATE = "20270117"

# Service periods used for frequency, routing, and fleet modeling.
# (name, start hour, end hour, duration minutes, weekday demand share)
PERIODS: list[tuple[str, int, int, int, float]] = [
    ("am_peak", 6, 9, 180, 0.20),
    ("midday", 9, 15, 360, 0.30),
    ("pm_peak", 15, 18, 180, 0.23),
    ("evening", 18, 22, 240, 0.16),
    ("night", 22, 6, 480, 0.11),
]
PERIOD_NAMES = [p[0] for p in PERIODS]
PERIOD_MINUTES = {p[0]: p[3] for p in PERIODS}
PERIOD_DEMAND_SHARE = {p[0]: p[4] for p in PERIODS}

# Published system constraints and reference values.
CTA_FACTS_2026 = {
    "buses": 2012,
    "bus_routes": 127,  # includes seasonal/special-event routes not in the Dec 2026 GTFS
    "bus_stops": 10667,
    "bus_trips_per_day": 18911,
    "route_miles": 1526,
    "operating_budget_usd": 2.231e9,
    "avg_weekday_rides_2025_total": 1_042_505,
    "avg_weekday_bus_rides_2025": 621_159,
    "annual_bus_rides_2025": 199_600_000,
    "source": "https://www.transitchicago.com/about/facts.aspx (accessed Dec 2026)",
}

# NTD 2025 Annual Agency Profile, Chicago Transit Authority (NTD ID 50066), Bus mode.
NTD_2025_BUS = {
    "unlinked_passenger_trips": 199_648_790,
    "vehicle_revenue_hours": 5_993_696,
    "vehicle_revenue_miles": 54_655_086,
    "passenger_miles": 488_692_026,
    "operating_expense_usd": 1_162_549_720,
    "cost_per_vrh_usd": 193.96,
    "cost_per_upt_usd": 5.82,
    "upt_per_vrh": 33.3,
    "source": "https://transit.dot.gov/sites/fta.dot.gov/files/transit_agency_profile_doc/2025/50066.pdf",
}

# Behavioral assumptions (validated/anchored against published literature and
# calibrated in the model; see README for sources and sensitivity checks).
TARGET_FREQUENCY_ELASTICITY = 0.45  # ridership elasticity wrt frequency/service
WAIT_TIME_WEIGHT = 1.5  # perceived generalized-cost weight on wait time
RELIABILITY_FACTOR = 1.2  # actual wait = 0.5 * headway * reliability factor
ACCESS_WALK_MIN = 3.0  # zone access walk to a bus stop
EGRESS_WALK_MIN = 2.0
TRANSFER_PENALTY_MIN = 3.0
LOGIT_THETA = 0.25  # scale parameter on generalized minutes
BUS_CAPACITY = 60  # riders per bus, planning capacity
FLEET_SIZE = CTA_FACTS_2026["buses"]

# Demand synthesis parameters (see README for rationale and validation).
# LODES commute flows are local-share weighted because long commutes are
# disproportionately carried by rail/car; a local non-work gravity component
# fills the non-commute share of bus trips. Calibrated so the baseline model's
# average bus trip length matches NTD 2025 (2.45 passenger miles per boarding).
COMMUTE_DISTANCE_DECAY_PER_KM = 0.024
NONWORK_GRAVITY_SCALE_KM = 3.8
COMMUTE_SHARE_BY_PERIOD = {
    "am_peak": 0.55,
    "midday": 0.30,
    "pm_peak": 0.55,
    "evening": 0.20,
    "night": 0.15,
}
EXPECTED_UNLINKED_TRIP_MILES = 2.45  # NTD 2025 passenger miles / UPT
