# Optimizing the CTA Bus System: Data, Digital Twin, and Scenarios

## Executive summary

- **Baseline.** The December 2026 GTFS schedule provides 16,927 weekday vehicle-hours on 124 bus routes, with 1,627 peak scheduled buses out of a 2,012-bus fleet. Calibrated average weekday ridership is 630,156 boardings (CTA trailing-12-month average; 199.6 million bus rides/year in 2025).
- **Service-neutral optimization works.** Reallocating the same weekday service hours to higher-ridership route-periods (S2) raises simulated ridership by **+8.5%** with no added service hours and 1,782 peak buses (within the 2,012 fleet), reducing average journey time from 35.2 to 33.2 minutes.
- **Bus priority + reinvestment is the largest lever modeled.** A 15% runtime reduction on the top 20 routes (carrying 44% of boardings) and reinvesting freed hours (S4b) raises simulated ridership by **+16.9%** at constant operating cost, holding peak buses to 1,732.
- **New operating hours help but consume fleet headroom.** A 10% service-hour increase (S3) yields **+12.4%** ridership and would require 1,948 peak buses, leaving 64 spare buses in the 2,012-bus fleet; the marginal annual cost is about $4.68 per added ride.
- **Network consolidation (S5)** yields +8.8% ridership by dropping up to 10 low-productivity routes and reallocating their hours, but the equity trade-off matters: Q1 (lowest-income) Chicago community areas see +7.7% ridership vs +14.3% in Q4. The equity-weighted S6 alternative gives **+18.6%** ridership in Q1 and raises Q1's share of Chicago boardings to 31.3% (from 28.5%) while retaining +7.2% system ridership.
- **Model validation.** Baseline calibrated route boardings correlate r=0.996 with observed route ridership (weighted MAPE 5.7%), zone boardings correlate r=0.987 with stop-usage-derived targets, and the baseline model averages 2.51 passenger miles per boarding vs the NTD 2025 observed 2.45 miles.

## 1. Data and system constraints

All inputs are public and reproducible with `uv run python src/download_data.py && uv run python src/build_data.py`.

| Constraint / input | Value | Source |
|---|---:|---|
| Bus fleet | 2,012 buses | CTA Facts at a Glance (2026) |
| Bus routes | 127 (CTA); 124 in GTFS schedule | CTA Facts; GTFS |
| Bus stops | 10,667 (CTA); 10,635 served on modeled weekday | CTA Facts; GTFS |
| Scheduled weekday trips | 19,270 (GTFS) vs 18,911 (CTA Facts) | GTFS; CTA Facts |
| Weekday revenue vehicle-hours | 16,927 | GTFS representative weekday (2027-01-13) |
| Peak scheduled blocks | 1,627 (81% of fleet; 385 spare) | GTFS block/chained-trip intervals |
| 2025 bus operating expense | $1.163B | NTD 2025 Agency Profile |
| 2025 bus vehicle revenue hours | 5,993,696 | NTD 2025 |
| Cost per vehicle revenue hour | $193.96 | NTD 2025 |
| Cost per unlinked trip | $5.82 | NTD 2025 |
| 2025 bus unlinked passenger trips | 199,648,790 | NTD 2025 |
| Average bus trip length | 2.45 miles/boarding | NTD 2025 passenger miles / UPT |
| Trailing-12m avg weekday bus rides (124 routes) | 630,156 | CTA monthly route ridership (Nov 2025-Oct 2026) |
| Oct 2026 avg weekday bus rides | 702,257 | CTA monthly route ridership |
| Commute OD flows modeled (LODES 2024) | 1,086,121 trips across 105 zones | LEHD LODES8 IL main |

The modeled zone system has 77 Chicago community areas and 28 suburban municipality zones (105 total) built from LODES 2024 tract-to-tract commute flows and ACS 5-year community-area demographics. Bus stop usage from CTA's October 2012 weekday stop dataset provides the stop-level spatial distribution, scaled to current route ridership.

**Primary sources:** CTA GTFS (`https://www.transitchicago.com/downloads/sch_data/google_transit.zip`), CTA ridership datasets on Chicago Open Data (`bynn-gwxy`, `jyb9-n7fm`, `mq3i-nnqe`, `6iiy-9s97`), ACS community-area table (`t68z-cikk`), LEHD LODES8 Illinois main OD 2024 (`https://lehd.ces.census.gov/data/lodes/LODES8/il/od/il_od_main_JT00_2024.csv.gz`), TIGER 2024 tract/place boundaries, CTA Facts at a Glance 2026, and the FTA NTD 2025 CTA agency profile (NTD ID 50066).

## 2. Baseline metrics and digital twin

The digital twin is a zone-based frequency assignment model:

- **Supply:** GTFS route-zone runtimes (median observed scheduled runtimes) and route-zone frequencies by five time periods (AM peak, midday, PM peak, evening, night).
- **Demand:** LODES commute OD weighted toward transit-propensity zones from stop usage, combined with a doubly-constrained local non-work gravity component (period-specific commute/non-work shares).
- **Choice:** Recursive-logit assignment on a zone-route graph with wait time = 1.2 x half-headway, perceived wait weight 1.5, transfer penalty 3 min, access/egress walks, in-vehicle time, and calibrated route utility offsets.
- **Demand response:** Generalized-cost changes scale OD demand with a power-law elasticity calibrated so a uniform 1% frequency increase raises ridership by 0.45% (realized baseline check: 0.454).

| Baseline indicator | Value |
|---|---:|
| Average weekday boardings (calibrated) | 630,156 |
| Linked person-trips | 472,233 |
| Boardings per linked trip | 1.334 |
| Transfer rate (transfer boardings / all boardings) | 25.1% |
| Average in-vehicle time | 20.0 min |
| Average wait time | 9.2 min |
| Average walk + transfer time | 6.0 min |
| Average journey time | 35.2 min |
| Average trip length (passenger miles/boarding) | 2.51 mi (NTD target 2.45) |
| Mean route load factor (planning capacity 60/bus) | 0.16 |
| Annualized ridership (NTD 2025 scaling) | 199.6 million |
| Annualized operating cost | $1.163B |
| Cost per rider | $5.82 |
| Route fit vs observed (r / weighted MAPE) | 0.996 / 5.7% |
| Zone fit vs stop-usage target (r) | 0.987 |
| Zone fit vs raw 2012 stop boardings (r) | 0.979 |

![Baseline service overview](figures/fig1_service_baseline.png)

![Model validation and spatial demand](figures/fig2_validation.png)

![Frequency elasticity validation](figures/fig6_elasticity.png)

## 3. Baseline operating metrics by top routes

Top 15 routes by observed average weekday boardings:

| Route | Name | Weekday boardings | Vehicle-hours | Riders/hour | Avg load factor |
|---|---|---:|---:|---:|---:|
| 9 | Ashland | 18,244 | 459.8 | 43.4 | 0.24 |
| 53 | Pulaski | 18,213 | 497.1 | 37.7 | 0.21 |
| 79 | 79th | 17,692 | 450.2 | 39.4 | 0.15 |
| 66 | Chicago | 16,508 | 420.9 | 35.9 | 0.11 |
| 8 | Halsted | 16,169 | 435.0 | 39.9 | 0.21 |
| 3 | King Drive | 15,160 | 341.9 | 45.2 | 0.22 |
| 77 | Belmont | 14,925 | 356.3 | 38.7 | 0.14 |
| 20 | Madison | 14,414 | 293.7 | 46.9 | 0.22 |
| 4 | Cottage Grove | 14,402 | 370.2 | 39.2 | 0.16 |
| 49 | Western | 14,115 | 395.6 | 40.8 | 0.24 |
| 22 | Clark | 13,730 | 308.1 | 42.5 | 0.18 |
| 82 | Kimball-Homan | 13,484 | 350.0 | 40.0 | 0.21 |
| 63 | 63rd | 12,925 | 272.3 | 50.5 | 0.18 |
| 151 | Sheridan | 12,344 | 297.2 | 40.2 | 0.11 |
| 72 | North | 11,635 | 269.4 | 39.9 | 0.14 |

Service is highly concentrated: the top 15 routes carry 35.5% of weekday boardings and use 32.6% of service hours. Riders per vehicle-hour ranges from 6.0 to 55.1.

## 4. Scenarios and results

| Scenario | Intervention | Boardings/day | Δ ridership | Service hrs/day | Δ hours | Avg journey (min) | Peak buses | Annual cost ($M) | Cost/rider |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | Current Dec 2026 GTFS schedule | 630,156 | +0.00% | 16,927 | +0.0% | 35.2 | 1,627 | $1,163M | $5.82 |
| S1 Headway rationalization | 20-40 min headway cells -> 15 or 45 min; hours neutral | 655,379 | +4.00% | 16,927 | +0.0% | 33.9 | 1,635 | $1,163M | $5.60 |
| S2 Frequency optimization | Continuous frequency optimization; hours neutral, fleet cap | 683,624 | +8.48% | 16,927 | +0.0% | 33.2 | 1,782 | $1,163M | $5.37 |
| S3 +10% hours expansion | Frequency optimization with +10% service hours | 708,606 | +12.45% | 18,619 | +10.0% | 32.4 | 1,948 | $1,279M | $5.70 |
| S4 Bus priority | 15% faster runtimes on top 20 routes | 659,914 | +4.72% | 15,912 | -6.0% | 34.2 | 1,541 | $1,093M | $5.23 |
| S4b Priority + reinvest | 15% faster top 20 routes + reinvest freed hours | 736,434 | +16.87% | 16,927 | +0.0% | 31.6 | 1,732 | $1,163M | $4.98 |
| S5 Network consolidation | Drop 10 lowest-productivity routes; reallocate hours | 685,452 | +8.77% | 16,927 | +0.0% | 33.1 | 1,782 | $1,163M | $5.35 |
| S6 Equity-weighted optimization | Equity-weighted frequency optimization; hours neutral | 675,551 | +7.20% | 16,927 | +0.0% | 33.2 | 1,729 | $1,163M | $5.43 |

### Demand elasticity sensitivity for S2

| Assumed frequency elasticity | S2 ridership Δ | Avg wait (min) | Avg journey (min) |
|---:|---:|---:|---:|
| 0.30 | +6.20% | 7.46 | 33.57 |
| 0.45 | +8.48% | 7.33 | 33.18 |
| 0.60 | +11.17% | 7.20 | 32.75 |

![Scenario comparison](figures/fig3_scenarios.png)

![Schedule changes](figures/fig4_schedule_changes.png)

### Scenario notes

- **S1_headway_rationalization** — All route-periods with 20-40 min scheduled headways are moved to 15 min (if high ridership/hour) or 45 min; net hour savings are reallocated to high-productivity non-band route-periods so total hours stay constant. 5 of 104 route-periods with 20-40 min scheduled headways were upgraded to 15 min and 99 moved to 45 min; the net 489 vehicle-hours saved in the band were reallocated across 47 higher-productivity non-band route-periods so total hours stayed constant.
- **S2_frequency_optimization** — Maximize ridership with the same total weekday service hours by reallocating frequencies across route-periods (bounds: 5-60 min daytime, 10-90 min night, 50% max cut, 3x max boost; fleet cap 2,012).
- **S3_fleet_expansion** — Frequency optimization with a 10% weekday service-hour increase, using spare fleet up to 2,012 buses.
- **S4_bus_priority** — 15% runtime reduction on the top 20 routes (bus lanes/signal priority) with no schedule change. Top 20 routes carry 43.9% of baseline boardings.
- **S4b_priority_plus_reinvest** — 15% runtime reduction on the top 20 routes, with the freed vehicle-hours reinvested into frequency (operating cost held constant). Top 20 routes carry 43.9% of baseline boardings.
- **S5_network_consolidation** — Discontinue up to 10 lowest-productivity routes (riders/service hour below 22) where coverage is preserved, and reallocate all saved hours to remaining high-productivity route-periods. Discontinued routes: 55N, 55A, 62H, 111A, 111, 100, 54A, 112, 125, 43 (344 weekday vehicle-hours, reallocated to remaining routes).
- **S6_equity_frequency_optimization** — Service-hour-neutral frequency optimization with ridership weighted 1 + low-income-quartile boarding share, and service hours on equity-exposed routes cannot fall below baseline.

## 5. Equity analysis

Chicago community areas are grouped into quartiles by approximate median household income. Q1 is the lowest-income quartile. Ridership is measured where riders board; service hours are allocated to zones in proportion to route boardings by zone.

| Scenario | Q1 ridership Δ | Q4 ridership Δ | Q1 service-hours Δ | Q4 service-hours Δ | Q1 share of CA boardings |
|---|---:|---:|---:|---:|---:|
| Baseline | +0.0% | +0.0% | +0.0% | +0.0% | 28.5% (base 28.5%) |
| S1 Headway rationalization | +2.3% | +7.4% | +0.9% | +0.5% | 27.9% (base 28.5%) |
| S2 Frequency optimization | +7.2% | +13.9% | +1.1% | +3.7% | 28.0% (base 28.5%) |
| S3 +10% hours expansion | +11.1% | +17.7% | +11.0% | +14.4% | 28.0% (base 28.5%) |
| S4 Bus priority | +5.1% | +4.9% | -7.0% | -6.2% | 28.5% (base 28.5%) |
| S4b Priority + reinvest | +15.5% | +22.7% | -0.1% | +4.3% | 27.9% (base 28.5%) |
| S5 Network consolidation | +7.7% | +14.3% | +1.7% | +4.4% | 28.0% (base 28.5%) |
| S6 Equity-weighted optimization | +18.6% | +6.6% | +16.2% | -3.5% | 31.3% (base 28.5%) |

- **S2 local distribution:** largest community-area gains: Lower West Side (+26%), Near South Side (+25%), Lincoln Square (+24%); largest losses: Morgan Park (-33%), West Pullman (-26%), Edison Park (-24%). Average quartile results hide these corridor-level losses, which is why coverage/equity guardrails matter.
- **S5 local distribution:** largest community-area gains: Lower West Side (+26%), Near South Side (+26%), Lincoln Square (+25%); largest losses: Morgan Park (-38%), Hegewisch (-34%), Mount Greenwood (-28%). Average quartile results hide these corridor-level losses, which is why coverage/equity guardrails matter.

![Equity analysis](figures/fig5_equity.png)

## 6. Recommendations

1. **Reallocate frequencies before adding budget (S2/S6).** The largest no-cost ridership gains come from moving service hours out of low-productivity route-periods into high-productivity corridors; an equity-weighted variant can capture much of the gain while protecting lowest-income neighborhoods.

2. **Prioritize bus speed on high-ridership corridors (S4/S4b).** Recovering scheduled-vs-actual speed gap (scheduled speeds average ~10.9 mph vs ~9.1 mph in NTD) and reducing runtimes on the top 20 routes has strong leverage, and freed vehicle-hours can be reinvested into frequency. Capital costs of bus lanes/signal priority are not included here.

3. **Use the 385-bus spare fleet selectively.** A 10% service-hour expansion still fits within the 2,012-bus fleet in the model, but leaves only 64 spare buses and has a material marginal cost; target expansion to route-periods where headways are long and ridership per vehicle-hour is high.

4. **Apply coverage and equity guardrails to consolidation.** Dropping low-productivity routes (S5) improves average ridership but can reduce service in lower-income areas; combine only with explicit replacement service or the S6 equity weighting.

5. **Measure stop-level and time-of-day ridership before implementation.** The 2012 stop-level distribution and aggregate frequency elasticity are the main sources of uncertainty; a 2026 stop-level/APC validation and a small set of pilot frequency changes would sharpen the model.

## 7. Limitations

- The demand model uses LODES commute flows plus a local non-work gravity component; it does not model rail as a competing mode or exact schedule/transfer coordination. Route biases absorb unobserved route attractiveness.
- Stop-level spatial demand is inferred from CTA's October 2012 weekday stop usage scaled to 2026 route totals; neighborhood boarding patterns may have shifted, and the high zone-fit correlation is partly in-sample because the zone target is built from the same stop dataset. The 2012 dataset does not give route-to-route OD, so OD is synthesized from LODES + gravity constraints.
- The service-hour budget and fleet constraints use the December 2026 GTFS schedule and published CTA/NTD 2025-2026 values. Cost changes scale with weekday vehicle-hours; garage capacity, capital costs, and fare revenue are not modeled.
- Frequency elasticity is calibrated to 0.45 (published bus service elasticities typically 0.3-0.8); scenario results are sensitivity-tested in the model. Schedule changes are continuous multipliers; real schedules require integer trips, crew rostering, and garage assignment.

## 8. Reproducibility

```sh
uv sync
uv run python src/download_data.py
uv run python src/build_data.py
uv run python src/run_analysis.py
uv run pytest
```

Outputs: `outputs/scenario_metrics.csv`, `outputs/baseline_route_metrics.csv`, `outputs/baseline_zone_metrics.csv`, `outputs/scenario_schedule_changes.csv`, `outputs/validation.json`, and figures in `outputs/figures/`.
