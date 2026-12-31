# CTA Bus System Analysis & Optimization

A reproducible, public-data digital twin of the Chicago Transit Authority (CTA) bus system, with baseline constraints/metrics, calibrated demand simulation, and alternative frequency/network scenarios.

**Start with the full report: [`outputs/report.md`](outputs/report.md).**

## What is here

| Path | Purpose |
|---|---|
| `src/download_data.py` | Downloads CTA GTFS, CTA monthly/stop ridership, ACS community-area data, LODES 2024 commute flows, and TIGER boundaries |
| `src/build_data.py` | Builds the 105-zone (77 Chicago community areas + 28 suburban) network, service metrics, route/zone demand targets, equity indicators, and commute OD |
| `src/model.py` | Calibrated zone-based frequency assignment digital twin (logit route/transfer choice, route utility calibration, elasticity-calibrated demand response) |
| `src/scenarios.py` | Scenario definitions and exact water-filling service-allocation optimizer (service-hour budget, fleet cap, equity constraints) |
| `src/run_analysis.py` | Runs calibration/validation/scenarios, writes CSVs, figures, and the Markdown report |
| `tests/` | Unit tests for demand response, gravity margins, peak-fleet accounting, and the allocation solver |
| `outputs/` | Report, validation JSON, scenario metrics, schedules, and figures |

## Key grounded constraints

- CTA Facts at a Glance (2026): 2,012 buses, 127 routes (124 in Dec 2026 GTFS), 10,667 stops.
- December 2026 GTFS weekday: 19,270 bus trips (CTA facts: 18,911), 16,927 revenue vehicle-hours, 1,627 peak scheduled blocks → 385 spare buses.
- NTD 2025 bus profile: 199.6M unlinked trips, 5.99M vehicle revenue hours, $1.162B operating expense ($193.96/VRH, $5.82/rider), 2.45 passenger miles per boarding.
- Demand: LODES 2024 IL commute flows (1.09M in-zone trips), CTA trailing-12-month route ridership (630,156 average weekday boardings across 124 routes), and CTA 2012 weekday stop usage scaled to current route ridership.

## Quick start

```sh
uv sync
uv run python src/download_data.py
uv run python src/build_data.py
uv run python src/run_analysis.py
uv run pytest
```

The full pipeline takes roughly two minutes locally (calibration is about 30 seconds; scenarios add about 20 seconds).

## Headline results (baseline calibrated model)

| Scenario | Weekday boardings change | Service hours change | Avg journey | Peak buses |
|---|---:|---:|---:|---:|
| Baseline | — | — | 35.2 min | 1,627 |
| S1 30-min headway rationalization | +4.0% | 0% | 33.9 min | 1,635 |
| S2 Frequency reallocation (hours neutral) | +8.5% | 0% | 33.2 min | 1,782 |
| S3 +10% service hours | +12.5% | +10% | 32.4 min | 1,948 |
| S4 Bus priority (15% faster top 20 routes) | +4.7% | -6.0% | 34.2 min | 1,541 |
| S4b Bus priority + reinvest saved hours | +16.9% | 0% | 31.6 min | 1,732 |
| S5 Network consolidation (10 routes) | +8.8% | 0% | 33.1 min | 1,782 |
| S6 Equity-weighted frequency optimization | +7.2% | 0% | 33.2 min | 1,729 |

See `outputs/report.md` for methodology, validation, equity analysis, limitations, and recommendations.
