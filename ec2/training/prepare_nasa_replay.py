#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import re
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional


DEFAULT_URL = "http://ita.ee.lbl.gov/traces/NASA_access_log_Jul95.gz"

LOG_PATTERN = re.compile(
    r'^(?P<host>\S+) \S+ \S+ \[(?P<timestamp>[^\]]+)\] '
    r'"(?P<request>[^"]*)" (?P<status>\S+) (?P<bytes>\S+)'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare a NASA HTTP access-log sample as replay-ready CSV for the Kinesis producer."
    )
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--raw-gz", default="datasets/NASA_access_log_Jul95.gz")
    parser.add_argument("--output", default="datasets/nasa_replay_12000.csv")
    parser.add_argument("--records", type=int, default=12000)
    parser.add_argument("--start-time", default="2026-04-15T00:00:00Z")
    parser.add_argument(
        "--span-days",
        type=float,
        default=7.0,
        help="Time-shift selected records evenly across this many days.",
    )
    return parser.parse_args()


def parse_iso(value: str) -> datetime:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def iso_z(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def download_if_needed(url: str, target: Path) -> None:
    if target.exists() and target.stat().st_size > 0:
        print(f"[INFO] Using existing {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Downloading {url} -> {target}")
    urllib.request.urlretrieve(url, target)


def endpoint_from_request(request: str) -> str:
    parts = request.split()
    if len(parts) >= 2 and parts[1].startswith("/"):
        endpoint = parts[1].split("?", 1)[0]
        return endpoint[:250] or "/"
    return "/unknown"


def deterministic_latency(status_code: int, bytes_sent: int, endpoint: str) -> int:
    digest = hashlib.md5(endpoint.encode("utf-8")).hexdigest()
    jitter = int(digest[:4], 16) % 80
    size_component = min(bytes_sent / 8000.0, 250.0)
    status_component = 0
    if 400 <= status_code < 500:
        status_component = 35
    elif status_code >= 500:
        status_component = 160
    return int(max(25, min(2500, 85 + jitter + size_component + status_component)))


def parse_status(value: str) -> Optional[int]:
    try:
        status = int(value)
        if 100 <= status <= 599:
            return status
    except ValueError:
        return None
    return None


def parse_bytes(value: str) -> int:
    try:
        return int(value)
    except ValueError:
        return 0


def main() -> int:
    args = parse_args()
    raw_path = Path(args.raw_gz)
    out_path = Path(args.output)
    download_if_needed(args.url, raw_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    start_time = parse_iso(args.start_time)
    step_seconds = (args.span_days * 24 * 3600) / max(args.records, 1)
    written = 0
    scanned = 0

    with gzip.open(raw_path, "rt", encoding="latin-1", errors="replace") as src, out_path.open(
        "w", newline="", encoding="utf-8"
    ) as dst:
        writer = csv.DictWriter(
            dst,
            fieldnames=[
                "timestamp",
                "endpoint",
                "status_code",
                "latency_ms",
                "ip_address",
                "service_id",
            ],
        )
        writer.writeheader()

        for line in src:
            scanned += 1
            match = LOG_PATTERN.match(line.strip())
            if not match:
                continue
            status = parse_status(match.group("status"))
            if status is None:
                continue
            endpoint = endpoint_from_request(match.group("request"))
            bytes_sent = parse_bytes(match.group("bytes"))
            timestamp = iso_z(start_time + timedelta(seconds=written * step_seconds))
            writer.writerow(
                {
                    "timestamp": timestamp,
                    "endpoint": endpoint,
                    "status_code": status,
                    "latency_ms": deterministic_latency(status, bytes_sent, endpoint),
                    "ip_address": match.group("host"),
                    "service_id": "public-nasa-web",
                }
            )
            written += 1
            if written >= args.records:
                break

    print(f"[INFO] Scanned {scanned} raw NASA rows")
    print(f"[INFO] Wrote {written} replay rows to {out_path}")
    print(f"[INFO] Synthetic timestamp step: {step_seconds:.2f}s across {args.span_days} day(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
