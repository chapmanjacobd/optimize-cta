#!/usr/bin/env python3
"""Download the public datasets used by the CTA bus analysis.

All sources are public:
- CTA GTFS schedule (transitchicago.com)
- City of Chicago open data (Socrata): ridership and ACS community-area tables
- US Census LEHD LODES 2024 workplace-residence commute flows (Illinois, main)
- US Census TIGER 2024 tract and place boundaries for Illinois
- CTA Facts at a Glance / NTD 2025 agency profile values are recorded in
  src/common.py as published reference constraints.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

URLS: dict[str, str] = {
    "google_transit.zip": "https://www.transitchicago.com/downloads/sch_data/google_transit.zip",
    "bus_route_monthly.csv": "https://data.cityofchicago.org/resource/bynn-gwxy.csv?$limit=50000",
    "bus_route_daily_2015plus.csv": (
        "https://data.cityofchicago.org/resource/jyb9-n7fm.csv"
        "?$limit=1500000&$where=date%20%3E=%20%272015-01-01T00%3A00%3A00%27"
    ),
    "bus_stop_boardings_2012.csv": "https://data.cityofchicago.org/resource/mq3i-nnqe.csv?$limit=50000",
    "daily_boardings.csv": "https://data.cityofchicago.org/resource/6iiy-9s97.csv?$limit=50000",
    "annual_boardings.csv": "https://data.cityofchicago.org/resource/w8km-9pzd.csv?$limit=50000",
    "acs_ca.csv": "https://data.cityofchicago.org/resource/t68z-cikk.csv?$limit=5000",
    "community_areas.geojson": "https://data.cityofchicago.org/resource/igwz-8jzy.geojson?$limit=200",
    "il_od_main_JT00_2024.csv.gz": (
        "https://lehd.ces.census.gov/data/lodes/LODES8/il/od/il_od_main_JT00_2024.csv.gz"
    ),
    "il_tracts_2024.zip": "https://www2.census.gov/geo/tiger/TIGER2024/TRACT/tl_2024_17_tract.zip",
    "il_places_2024.zip": "https://www2.census.gov/geo/tiger/TIGER2024/PLACE/tl_2024_17_place.zip",
}


def download(name: str, url: str, force: bool = False) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    dest = RAW / name
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"exists  {name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    print(f"fetch   {name}")
    subprocess.run(
        ["curl", "-fsSL", "--retry", "3", "--max-time", "600", "-o", str(dest), url],
        check=True,
    )
    print(f"saved   {name} ({dest.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    for name, url in URLS.items():
        download(name, url)
    gtfs_dir = RAW / "gtfs"
    if not (gtfs_dir / "stop_times.txt").exists():
        gtfs_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["unzip", "-q", "-o", str(RAW / "google_transit.zip"), "-d", str(gtfs_dir)],
            check=True,
        )
        print("unzipped google_transit.zip -> data/raw/gtfs")


if __name__ == "__main__":
    main()
