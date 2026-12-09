#!/usr/bin/env python3
"""Download and validate official Divvy and NOAA inputs.

Raw data stay under git-ignored data/raw directories. The generated manifest
contains only source metadata, checksums, and validation summaries.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import random
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable, TypeVar

ROOT = Path(__file__).resolve().parents[1]
DIVVY_DIR = ROOT / "data/raw/divvy"
NOAA_DIR = ROOT / "data/raw/noaa"
TABLE_DIR = ROOT / "outputs/tables"
MANIFEST_PATH = TABLE_DIR / "00_download_manifest.json"
DIVVY_S3_ROOT = "https://divvy-tripdata.s3.amazonaws.com"
DIVVY_S3_FALLBACK_ROOT = "https://s3.amazonaws.com/divvy-tripdata"
DIVVY_SYSTEM_DATA_URL = "https://divvybikes.com/system-data"
GBFS_DISCOVERY_URL = "https://gbfs.divvybikes.com/gbfs/2.3/gbfs.json"
STATION_FALLBACK_URL = (
    "https://data.cityofchicago.org/Transportation/Divvy-Bicycle-Stations/bbyy-e7gq"
)
NOAA_STATIONS = ("USW00094846", "USW00014819")
NOAA_DATA_TYPES = ("PRCP", "SNWD", "SNOW", "AWND", "TMAX", "TMIN")
SOURCE_LABEL = "Divvy System Data & NOAA NCEI"
USER_AGENT = "divvy-noaa-eda-downloader/1.0 (academic reproducibility script)"
LOG = logging.getLogger("download_data")
T = TypeVar("T")


def parse_months(value: str) -> list[int]:
    """Parse comma-separated months and inclusive ranges, e.g. 1-3,6,12."""
    months: set[int] = set()
    try:
        for token in value.split(","):
            token = token.strip()
            if not token:
                continue
            if "-" in token:
                start_text, end_text = token.split("-", 1)
                start, end = int(start_text), int(end_text)
                if start > end:
                    raise ValueError("range start exceeds range end")
                months.update(range(start, end + 1))
            else:
                months.add(int(token))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid month expression {value!r}: {exc}"
        ) from exc
    if not months or min(months) < 1 or max(months) > 12:
        raise argparse.ArgumentTypeError("months must be in the inclusive range 1..12")
    return sorted(months)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument(
        "--months", type=parse_months, default=parse_months("1-12"),
        metavar="RANGE",
        help="Comma-separated months/ranges, e.g. 1-12 or 1,3-5 (default: 1-12).",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite downloads.")
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument(
        "--range-workers",
        type=int,
        default=1,
        help=(
            "Parallel 1 MiB HTTP Range requests per Divvy ZIP; useful on a "
            "slow direct connection (default: 1, regular streaming download)."
        ),
    )
    parser.add_argument("--accessed-date", default=date.today().isoformat())
    args = parser.parse_args()
    if not 1900 <= args.year <= date.today().year:
        parser.error(f"--year must be between 1900 and {date.today().year}")
    if args.retries < 1:
        parser.error("--retries must be positive")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if not 1 <= args.range_workers <= 32:
        parser.error("--range-workers must be between 1 and 32")
    try:
        date.fromisoformat(args.accessed_date)
    except ValueError:
        parser.error("--accessed-date must be YYYY-MM-DD")
    return args


def setup_directories() -> None:
    for folder in (DIVVY_DIR, NOAA_DIR, TABLE_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def clean_synthetic_files() -> list[Path]:
    removed: list[Path] = []
    for folder in (DIVVY_DIR, NOAA_DIR):
        for path in sorted(folder.glob("synthetic_*")):
            if path.is_file() or path.is_symlink():
                path.unlink()
            elif path.is_dir():
                shutil.rmtree(path)
            else:
                continue
            removed.append(path)
            LOG.info("Removed synthetic fixture: %s", path.relative_to(ROOT))
    if not removed:
        LOG.info("No synthetic_* fixtures found in the raw-data directories")
    return removed


def retry(operation: Callable[[], T], label: str, attempts: int) -> T:
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except (OSError, TimeoutError, urllib.error.URLError) as exc:
            last_error = exc
            if attempt == attempts:
                break
            delay = min(2 ** (attempt - 1), 16) + random.uniform(0.0, 0.5)
            LOG.warning(
                "%s failed (%d/%d): %s; retrying in %.1fs",
                label, attempt, attempts, exc, delay,
            )
            time.sleep(delay)
    assert last_error is not None
    raise RuntimeError(
        f"{label} failed after {attempts} attempts: {last_error}"
    ) from last_error


def request(
    url: str, extra_headers: dict[str, str] | None = None
) -> urllib.request.Request:
    headers = {"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}
    if extra_headers:
        headers.update(extra_headers)
    return urllib.request.Request(
        url, headers=headers
    )


def fetch_bytes(url: str, timeout: float, retries: int) -> bytes:
    def once() -> bytes:
        with urllib.request.urlopen(request(url), timeout=timeout) as response:
            return response.read()
    return retry(once, url, retries)


def download_file(
    url: str, destination: Path, force: bool, timeout: float, retries: int
) -> str:
    """Stream a URL atomically; return downloaded or existing."""
    if destination.exists() and destination.stat().st_size > 0 and not force:
        LOG.info("Using existing non-empty file: %s", destination.relative_to(ROOT))
        return "existing"
    part = destination.with_name(f".{destination.name}.part")

    def once() -> None:
        part.unlink(missing_ok=True)
        try:
            with urllib.request.urlopen(
                request(url), timeout=timeout
            ) as response, part.open("wb") as output:
                shutil.copyfileobj(response, output, length=1024 * 1024)
            if part.stat().st_size == 0:
                raise OSError("server returned an empty response")
            os.replace(part, destination)
        except (Exception, KeyboardInterrupt):
            part.unlink(missing_ok=True)
            raise

    retry(once, url, retries)
    LOG.info(
        "Downloaded %s (%.2f MB)", destination.relative_to(ROOT),
        destination.stat().st_size / 1_000_000,
    )
    return "downloaded"


def download_file_ranges(
    url: str,
    destination: Path,
    force: bool,
    timeout: float,
    retries: int,
    workers: int,
    chunk_size: int = 1024 * 1024,
) -> str:
    """Download one S3 object with parallel byte ranges and atomic assembly."""
    if destination.exists() and destination.stat().st_size > 0 and not force:
        LOG.info("Using existing non-empty file: %s", destination.relative_to(ROOT))
        return "existing"

    def content_length() -> int:
        head = urllib.request.Request(
            url,
            method="HEAD",
            headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"},
        )
        with urllib.request.urlopen(head, timeout=timeout) as response:
            value = response.headers.get("Content-Length")
            if value is None or int(value) <= 0:
                raise OSError("HEAD response has no positive Content-Length")
            return int(value)

    total_size = retry(content_length, f"HEAD {url}", retries)
    ranges = [
        (start, min(start + chunk_size, total_size) - 1)
        for start in range(0, total_size, chunk_size)
    ]

    def get_range(start: int, end: int) -> bytes:
        label = f"{url} bytes={start}-{end}"

        def once() -> bytes:
            with urllib.request.urlopen(
                request(url, {"Range": f"bytes={start}-{end}"}),
                timeout=timeout,
            ) as response:
                data = response.read()
                if response.status != 206:
                    raise OSError(
                        f"server ignored Range request (HTTP {response.status})"
                    )
                expected = end - start + 1
                if len(data) != expected:
                    raise OSError(
                        f"short Range response: {len(data)} of {expected} bytes"
                    )
                return data

        return retry(once, label, retries)

    part = destination.with_name(f".{destination.name}.part")
    part.unlink(missing_ok=True)
    executor = ThreadPoolExecutor(max_workers=workers)
    futures = {
        executor.submit(get_range, start, end): (start, end)
        for start, end in ranges
    }
    try:
        with part.open("w+b") as output:
            output.truncate(total_size)
            completed = 0
            for future in as_completed(futures):
                start, _ = futures[future]
                data = future.result()
                output.seek(start)
                output.write(data)
                completed += 1
                LOG.info(
                    "Range progress %s: %d/%d chunks",
                    destination.name,
                    completed,
                    len(ranges),
                )
        if part.stat().st_size != total_size:
            raise OSError(
                f"assembled size {part.stat().st_size} != expected {total_size}"
            )
        os.replace(part, destination)
    except (Exception, KeyboardInterrupt):
        part.unlink(missing_ok=True)
        for future in futures:
            future.cancel()
        raise
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    LOG.info(
        "Downloaded %s with %d Range workers (%.2f MB)",
        destination.relative_to(ROOT),
        workers,
        destination.stat().st_size / 1_000_000,
    )
    return "downloaded"


def validate_divvy_zip(path: Path) -> list[str]:
    try:
        with zipfile.ZipFile(path) as archive:
            bad_member = archive.testzip()
            if bad_member is not None:
                raise ValueError(f"CRC check failed for ZIP member {bad_member!r}")
            csv_members = [
                item.filename for item in archive.infolist()
                if not item.is_dir()
                and item.filename.lower().endswith(".csv")
                and not item.filename.startswith("__MACOSX/")
                and "/__MACOSX/" not in item.filename
            ]
    except zipfile.BadZipFile as exc:
        raise ValueError(f"invalid ZIP file {path}: {exc}") from exc
    if not csv_members:
        raise ValueError(f"ZIP contains no usable CSV member: {path}")
    return csv_members


def gbfs_station_url(document: dict[str, object]) -> str:
    data = document.get("data")
    if not isinstance(data, dict):
        raise ValueError("GBFS discovery has no object-valued data field")
    feeds: object | None = data.get("feeds")
    if feeds is None and isinstance(data.get("en"), dict):
        feeds = data["en"].get("feeds")
    if feeds is None:
        for language_block in data.values():
            if (
                isinstance(language_block, dict)
                and isinstance(language_block.get("feeds"), list)
            ):
                feeds = language_block["feeds"]
                break
    if not isinstance(feeds, list):
        raise ValueError("GBFS discovery contains no feeds list")
    for feed in feeds:
        if (
            isinstance(feed, dict)
            and feed.get("name") == "station_information"
            and isinstance(feed.get("url"), str)
        ):
            return feed["url"]
    raise ValueError("GBFS discovery contains no station_information feed")


def validate_station_information(document: dict[str, object]) -> int:
    data = document.get("data")
    if not isinstance(data, dict):
        raise ValueError("station_information has no object-valued data field")
    stations = data.get("stations")
    if not isinstance(stations, list) or not stations:
        raise ValueError("station_information contains no stations")
    required = {"station_id", "name", "lat", "lon"}
    if not isinstance(stations[0], dict) or not required.issubset(stations[0]):
        raise ValueError(f"station records must include {sorted(required)}")
    return len(stations)


def download_stations(
    force: bool, timeout: float, retries: int
) -> tuple[Path, str, str, int]:
    destination = DIVVY_DIR / "divvy_station_information_gbfs.json"
    try:
        discovery_raw = fetch_bytes(GBFS_DISCOVERY_URL, timeout, retries)
        discovery = json.loads(discovery_raw.decode("utf-8-sig"))
        station_url = gbfs_station_url(discovery)
        status = download_file(station_url, destination, force, timeout, retries)
        document = json.loads(destination.read_text(encoding="utf-8-sig"))
        station_count = validate_station_information(document)
        LOG.info("Validated GBFS station_information: %d stations", station_count)
        return destination, station_url, status, station_count
    except (json.JSONDecodeError, OSError, RuntimeError, ValueError) as exc:
        raise RuntimeError(
            f"GBFS station discovery/download failed at {GBFS_DISCOVERY_URL}: {exc}. "
            f"Official Chicago Data Portal fallback: {STATION_FALLBACK_URL}"
        ) from exc


def noaa_url(year: int) -> str:
    return (
        "https://www.ncei.noaa.gov/access/services/data/v1"
        f"?dataset=daily-summaries&stations={','.join(NOAA_STATIONS)}"
        f"&startDate={year}-01-01&endDate={year}-12-31"
        f"&dataTypes={','.join(NOAA_DATA_TYPES)}&units=metric&format=csv"
        "&includeStationName=true&includeStationLocation=true"
    )


def validate_noaa_csv(path: Path, year: int) -> dict[str, object]:
    required_columns = {"STATION", "DATE", *NOAA_DATA_TYPES}
    dates_by_station: dict[str, set[date]] = {
        station: set() for station in NOAA_STATIONS
    }
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = sorted(required_columns - set(reader.fieldnames or []))
        if missing:
            raise ValueError(f"NOAA CSV is missing required columns: {missing}")
        for row in reader:
            station = (row.get("STATION") or "").strip()
            if station not in dates_by_station:
                continue
            try:
                observed = date.fromisoformat((row.get("DATE") or "").strip()[:10])
            except ValueError as exc:
                raise ValueError(f"invalid NOAA DATE value {row.get('DATE')!r}") from exc
            dates_by_station[station].add(observed)
    expected = {
        date.fromordinal(day)
        for day in range(
            date(year, 1, 1).toordinal(), date(year + 1, 1, 1).toordinal()
        )
    }
    coverage: dict[str, object] = {}
    for station, observed in dates_by_station.items():
        missing_dates = sorted(expected - observed)
        extra_dates = sorted(observed - expected)
        if missing_dates or extra_dates:
            preview = ", ".join(
                item.isoformat() for item in missing_dates[:5]
            ) or "none"
            raise ValueError(
                f"NOAA coverage validation failed for {station}: "
                f"{len(observed)}/{len(expected)} expected dates; "
                f"first missing dates: {preview}; extra dates: {len(extra_dates)}"
            )
        coverage[station] = {
            "unique_dates": len(observed),
            "date_min": min(observed).isoformat(),
            "date_max": max(observed).isoformat(),
        }
    return coverage


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_entry(
    path: Path, url: str, accessed_date: str, status: str, version: str,
    **metadata: object,
) -> dict[str, object]:
    return {
        "source_url": url,
        "local_path": path.relative_to(ROOT).as_posix(),
        "file_size_bytes": path.stat().st_size,
        "file_size_mb": round(path.stat().st_size / 1_000_000, 6),
        "sha256": sha256(path),
        "accessed_date": accessed_date,
        "data_version": version,
        "download_status": status,
        **metadata,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    args = parse_args()
    setup_directories()
    removed = clean_synthetic_files()
    files: list[dict[str, object]] = []

    for month in args.months:
        filename = f"{args.year}{month:02d}-divvy-tripdata.zip"
        canonical_url = f"{DIVVY_S3_ROOT}/{filename}"
        fallback_url = f"{DIVVY_S3_FALLBACK_ROOT}/{filename}"
        path = DIVVY_DIR / filename
        transfer = (
            download_file_ranges if args.range_workers > 1 else download_file
        )
        transfer_args = (
            (args.force, args.timeout, args.retries, args.range_workers)
            if args.range_workers > 1
            else (args.force, args.timeout, args.retries)
        )
        try:
            status = transfer(canonical_url, path, *transfer_args)
            url = canonical_url
        except RuntimeError as exc:
            LOG.warning(
                "Canonical S3 URL failed (%s); trying the same official bucket "
                "via its path-style URL: %s",
                exc,
                fallback_url,
            )
            status = transfer(fallback_url, path, *transfer_args)
            url = fallback_url
        members = validate_divvy_zip(path)
        LOG.info("Validated %s: %d CSV member(s)", filename, len(members))
        files.append(manifest_entry(
            path, url, args.accessed_date, status, f"{args.year}-{month:02d}",
            asset_type="divvy_monthly_trips", csv_members=members,
            landing_page=DIVVY_SYSTEM_DATA_URL,
        ))

    station_path, station_url, station_status, station_count = download_stations(
        args.force, args.timeout, args.retries
    )
    files.append(manifest_entry(
        station_path, station_url, args.accessed_date, station_status,
        "GBFS 2.3/current snapshot", asset_type="divvy_station_information",
        discovery_url=GBFS_DISCOVERY_URL, station_count=station_count,
    ))

    weather_url = noaa_url(args.year)
    weather_path = NOAA_DIR / f"noaa_chicago_{args.year}_daily.csv"
    weather_status = download_file(
        weather_url, weather_path, args.force, args.timeout, args.retries
    )
    coverage = validate_noaa_csv(weather_path, args.year)
    LOG.info("Validated NOAA daily coverage: %s", coverage)
    files.append(manifest_entry(
        weather_path, weather_url, args.accessed_date, weather_status,
        str(args.year), asset_type="noaa_daily_summaries", units="metric",
        stations=list(NOAA_STATIONS), data_types=list(NOAA_DATA_TYPES),
        coverage=coverage,
    ))

    total_bytes = sum(int(item["file_size_bytes"]) for item in files)
    manifest = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "accessed_date": args.accessed_date,
        "requested_year": args.year,
        "requested_months": args.months,
        "synthetic_files_removed": [
            path.relative_to(ROOT).as_posix() for path in removed
        ],
        "files": files,
        "summary": {
            "file_count": len(files),
            "total_size_bytes": total_bytes,
            "total_size_mb": round(total_bytes / 1_000_000, 6),
        },
        "provenance_footer": (
            f"Data Source: {SOURCE_LABEL} | Version/Accessed Date: "
            f"{args.accessed_date}"
        ),
        "license_note": (
            "Raw Divvy trip data remain under git-ignored data/raw and "
            "must not be redistributed."
        ),
    }
    MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    LOG.info("Wrote manifest: %s", MANIFEST_PATH.relative_to(ROOT))
    LOG.info(
        "Complete: %d files, %.2f MB",
        len(files), manifest["summary"]["total_size_mb"],
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, zipfile.BadZipFile) as exc:
        LOG.error("%s", exc)
        raise SystemExit(1)
