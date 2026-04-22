#!/usr/bin/env python3
"""
producer.py

Real-Time Log Producer for:
1) Synthetic structured log generation
2) Public dataset replay (CSV / JSONL / JSON array)

Project:
Real-Time Log Anomaly Detection with Rolling Model Retraining

Expected output schema per record:
{
  "timestamp": "2026-03-22T10:00:00Z",
  "endpoint": "/api/v1/search",
  "status_code": 200,
  "latency_ms": 123,
  "ip_address": "203.0.113.10",
  "service_id": "svc-auth"
}

Examples
--------
Synthetic normal traffic:
python3 producer.py \
  --mode synthetic \
  --rate 10 \
  --duration-seconds 120 \
  --scenario normal

Synthetic error burst:
python3 producer.py \
  --mode synthetic \
  --rate 20 \
  --duration-seconds 120 \
  --scenario error_burst

Replay CSV dataset:
python3 producer.py \
  --mode dataset \
  --dataset-path ./apache_logs.csv \
  --dataset-format csv \
  --timestamp-col timestamp \
  --endpoint-col endpoint \
  --status-col status_code \
  --latency-col latency_ms \
  --ip-col ip_address \
  --service-col service_id \
  --replay-rate 5

Replay JSONL dataset:
python3 producer.py \
  --mode dataset \
  --dataset-path ./logs.jsonl \
  --dataset-format jsonl \
  --replay-rate 10

Notes
-----
- Stream name is hardcoded by default to: st126118-mlops-stream
- AWS region is hardcoded to: us-east-1
- Kinesis PutRecords max batch size = 500 records per call.
- "rate" controls synthetic records/sec.
- "replay-rate" controls dataset replay records/sec.
- If dataset fields are missing, safe defaults are used.
"""

from __future__ import annotations

import argparse
import csv
import ipaddress
import json
import random
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional

import boto3
from botocore.exceptions import BotoCoreError, ClientError


# ---------------------------
# Configuration / constants
# ---------------------------

DEFAULT_STREAM_NAME = "st126118-mlops-stream"
AWS_REGION = "us-east-1"

DEFAULT_ENDPOINTS = [
    "/api/v1/login",
    "/api/v1/logout",
    "/api/v1/search",
    "/api/v1/orders",
    "/api/v1/products",
    "/api/v1/profile",
    "/health",
]

DEFAULT_SERVICES = [
    "svc-auth",
    "svc-catalog",
    "svc-order",
    "svc-user",
    "svc-gateway",
]

SUCCESS_CODES = [200, 201, 204]
CLIENT_ERROR_CODES = [400, 401, 403, 404, 429]
SERVER_ERROR_CODES = [500, 502, 503, 504]

KINESIS_BATCH_SIZE = 500


# ---------------------------
# Data model
# ---------------------------

@dataclass
class LogRecord:
    timestamp: str
    endpoint: str
    status_code: int
    latency_ms: int
    ip_address: str
    service_id: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "endpoint": self.endpoint,
            "status_code": self.status_code,
            "latency_ms": self.latency_ms,
            "ip_address": self.ip_address,
            "service_id": self.service_id,
        }


# ---------------------------
# Utility helpers
# ---------------------------

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def format_utc_iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def parse_utc_iso(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def safe_int(value: Any, default: int) -> int:
    try:
        if value is None or value == "":
            return default
        return int(float(str(value).strip()))
    except (ValueError, TypeError):
        return default


def safe_str(value: Any, default: str) -> str:
    if value is None:
        return default
    text = str(value).strip()
    return text if text else default


def normalize_timestamp(value: Any) -> str:
    """
    Best-effort timestamp normalization.
    Accepts:
    - ISO timestamps
    - Unix seconds / milliseconds
    - otherwise falls back to current UTC
    """
    if value is None or str(value).strip() == "":
        return utc_now_iso()

    raw = str(value).strip()

    if raw.isdigit():
        try:
            epoch = int(raw)
            if epoch > 10_000_000_000:
                epoch = epoch / 1000.0
            dt = datetime.fromtimestamp(epoch, tz=timezone.utc)
            return dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")
        except (ValueError, OSError):
            return utc_now_iso()

    try:
        raw = raw.replace("Z", "+00:00")
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    except ValueError:
        return utc_now_iso()


def random_ip() -> str:
    first_octet = random.choice([8, 13, 23, 31, 45, 52, 61, 77, 91, 103, 128, 151, 172, 185, 203])
    ip = ipaddress.IPv4Address(
        f"{first_octet}.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(1,254)}"
    )
    return str(ip)


def choose_partition_key(record: Dict[str, Any]) -> str:
    return safe_str(record.get("service_id"), "svc-unknown")


# ---------------------------
# Synthetic generation
# ---------------------------

def synthetic_status_and_latency(scenario: str) -> tuple[int, int]:
    if scenario == "normal":
        status_roll = random.random()
        if status_roll < 0.94:
            status = random.choice(SUCCESS_CODES)
        elif status_roll < 0.98:
            status = random.choice(CLIENT_ERROR_CODES)
        else:
            status = random.choice(SERVER_ERROR_CODES)
        latency = int(clamp(random.gauss(120, 35), 20, 500))
        return status, latency

    if scenario == "traffic_spike":
        status_roll = random.random()
        if status_roll < 0.90:
            status = random.choice(SUCCESS_CODES)
        elif status_roll < 0.97:
            status = random.choice(CLIENT_ERROR_CODES)
        else:
            status = random.choice(SERVER_ERROR_CODES)
        latency = int(clamp(random.gauss(180, 60), 30, 900))
        return status, latency

    if scenario == "error_burst":
        status_roll = random.random()
        if status_roll < 0.50:
            status = random.choice(SUCCESS_CODES)
        elif status_roll < 0.70:
            status = random.choice(CLIENT_ERROR_CODES)
        else:
            status = random.choice(SERVER_ERROR_CODES)
        latency = int(clamp(random.gauss(250, 120), 30, 2000))
        return status, latency

    if scenario == "latency_spike":
        status_roll = random.random()
        if status_roll < 0.86:
            status = random.choice(SUCCESS_CODES)
        elif status_roll < 0.94:
            status = random.choice(CLIENT_ERROR_CODES)
        else:
            status = random.choice(SERVER_ERROR_CODES)
        latency = int(clamp(random.gauss(1400, 350), 300, 5000))
        return status, latency

    return random.choice(SUCCESS_CODES), int(clamp(random.gauss(120, 35), 20, 500))


def generate_synthetic_record(scenario: str, timestamp: Optional[str] = None) -> LogRecord:
    status, latency = synthetic_status_and_latency(scenario)

    if scenario == "traffic_spike":
        endpoint = random.choices(
            population=DEFAULT_ENDPOINTS,
            weights=[1, 1, 5, 2, 5, 1, 1],
            k=1
        )[0]
    elif scenario == "error_burst":
        endpoint = random.choices(
            population=DEFAULT_ENDPOINTS,
            weights=[2, 1, 2, 5, 2, 1, 1],
            k=1
        )[0]
    elif scenario == "latency_spike":
        endpoint = random.choices(
            population=DEFAULT_ENDPOINTS,
            weights=[1, 1, 4, 3, 4, 1, 1],
            k=1
        )[0]
    else:
        endpoint = random.choice(DEFAULT_ENDPOINTS)

    return LogRecord(
        timestamp=timestamp or utc_now_iso(),
        endpoint=endpoint,
        status_code=status,
        latency_ms=latency,
        ip_address=random_ip(),
        service_id=random.choice(DEFAULT_SERVICES),
    )


def synthetic_stream(
    rate: int,
    duration_seconds: int,
    scenario: str,
    start_time: Optional[str],
    time_step_seconds: float,
    max_records: Optional[int],
) -> Iterator[Dict[str, Any]]:
    if rate <= 0:
        raise ValueError("rate must be > 0")
    if time_step_seconds <= 0:
        raise ValueError("time_step_seconds must be > 0")

    total_records = max_records if max_records is not None else rate * duration_seconds
    interval = 1.0 / rate
    simulated_start = None
    if start_time:
        simulated_start = parse_utc_iso(start_time)

    for idx in range(total_records):
        start = time.perf_counter()
        simulated_ts = None
        if simulated_start is not None:
            simulated_ts = format_utc_iso(simulated_start + timedelta(seconds=idx * time_step_seconds))
        yield generate_synthetic_record(scenario, timestamp=simulated_ts).to_dict()
        elapsed = time.perf_counter() - start
        sleep_for = max(0.0, interval - elapsed)
        time.sleep(sleep_for)


# ---------------------------
# Dataset replay
# ---------------------------

def load_json_array(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("JSON file must contain an array of objects.")
    return [item for item in data if isinstance(item, dict)]


def load_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    yield obj
            except json.JSONDecodeError:
                print(f"[WARN] Skipping malformed JSONL line {line_no}", file=sys.stderr)


def load_csv(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            yield dict(row)


def map_dataset_row_to_log(
    row: Dict[str, Any],
    timestamp_col: Optional[str],
    endpoint_col: Optional[str],
    status_col: Optional[str],
    latency_col: Optional[str],
    ip_col: Optional[str],
    service_col: Optional[str],
    default_service: str,
) -> Dict[str, Any]:
    timestamp_value = row.get(timestamp_col) if timestamp_col else row.get("timestamp")
    endpoint_value = row.get(endpoint_col) if endpoint_col else row.get("endpoint")
    status_value = row.get(status_col) if status_col else row.get("status_code")
    latency_value = row.get(latency_col) if latency_col else row.get("latency_ms")
    ip_value = row.get(ip_col) if ip_col else row.get("ip_address")
    service_value = row.get(service_col) if service_col else row.get("service_id")

    if endpoint_value in (None, ""):
        endpoint_value = (
            row.get("path")
            or row.get("url")
            or row.get("request")
            or row.get("uri")
            or "/unknown"
        )

    if status_value in (None, ""):
        status_value = row.get("status") or row.get("response_code") or 200

    if latency_value in (None, ""):
        latency_value = (
            row.get("response_time_ms")
            or row.get("duration_ms")
            or row.get("latency")
            or 100
        )

    if ip_value in (None, ""):
        ip_value = row.get("client_ip") or row.get("remote_addr") or random_ip()

    if service_value in (None, ""):
        service_value = default_service

    mapped = LogRecord(
        timestamp=normalize_timestamp(timestamp_value),
        endpoint=safe_str(endpoint_value, "/unknown"),
        status_code=safe_int(status_value, 200),
        latency_ms=safe_int(latency_value, 100),
        ip_address=safe_str(ip_value, random_ip()),
        service_id=safe_str(service_value, default_service),
    )
    return mapped.to_dict()


def dataset_stream(
    dataset_path: Path,
    dataset_format: str,
    replay_rate: int,
    loop: bool,
    max_records: Optional[int],
    timestamp_col: Optional[str],
    endpoint_col: Optional[str],
    status_col: Optional[str],
    latency_col: Optional[str],
    ip_col: Optional[str],
    service_col: Optional[str],
    default_service: str,
) -> Iterator[Dict[str, Any]]:
    if replay_rate <= 0:
        raise ValueError("replay_rate must be > 0")

    interval = 1.0 / replay_rate
    emitted_records = 0

    def get_iterable() -> Iterable[Dict[str, Any]]:
        if dataset_format == "csv":
            return load_csv(dataset_path)
        if dataset_format == "jsonl":
            return load_jsonl(dataset_path)
        if dataset_format == "json":
            return load_json_array(dataset_path)
        raise ValueError(f"Unsupported dataset_format: {dataset_format}")

    while True:
        any_rows = False
        for row in get_iterable():
            any_rows = True
            start = time.perf_counter()
            yield map_dataset_row_to_log(
                row=row,
                timestamp_col=timestamp_col,
                endpoint_col=endpoint_col,
                status_col=status_col,
                latency_col=latency_col,
                ip_col=ip_col,
                service_col=service_col,
                default_service=default_service,
            )
            emitted_records += 1
            if max_records is not None and emitted_records >= max_records:
                return
            elapsed = time.perf_counter() - start
            time.sleep(max(0.0, interval - elapsed))

        if not any_rows:
            raise ValueError("Dataset is empty or no valid rows could be read.")

        if not loop:
            break


# ---------------------------
# Kinesis publishing
# ---------------------------

class KinesisPublisher:
    def __init__(self, stream_name: str) -> None:
        self.stream_name = stream_name
        self.client = boto3.client("kinesis", region_name=AWS_REGION)

    def publish_records(self, records: List[Dict[str, Any]]) -> None:
        if not records:
            return

        entries = []
        for record in records:
            entries.append(
                {
                    "Data": json.dumps(record).encode("utf-8"),
                    "PartitionKey": choose_partition_key(record),
                }
            )

        try:
            response = self.client.put_records(
                StreamName=self.stream_name,
                Records=entries,
            )
        except (BotoCoreError, ClientError) as e:
            print(f"[ERROR] Kinesis put_records failed: {e}", file=sys.stderr)
            return

        failed_count = response.get("FailedRecordCount", 0)
        if failed_count:
            print(f"[WARN] Failed records in batch: {failed_count}", file=sys.stderr)

            retry_entries = []
            for original_entry, result in zip(entries, response.get("Records", [])):
                if "ErrorCode" in result:
                    retry_entries.append(original_entry)

            if retry_entries:
                try:
                    retry_resp = self.client.put_records(
                        StreamName=self.stream_name,
                        Records=retry_entries,
                    )
                    retry_failed = retry_resp.get("FailedRecordCount", 0)
                    if retry_failed:
                        print(f"[WARN] Retry still failed for {retry_failed} record(s).", file=sys.stderr)
                except (BotoCoreError, ClientError) as e:
                    print(f"[ERROR] Retry failed: {e}", file=sys.stderr)


# ---------------------------
# Main run loop
# ---------------------------

def chunked(iterator: Iterator[Dict[str, Any]], size: int) -> Iterator[List[Dict[str, Any]]]:
    batch: List[Dict[str, Any]] = []
    for item in iterator:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Synthetic + dataset replay producer for Kinesis.")

    parser.add_argument("--mode", choices=["synthetic", "dataset"], required=True)
    parser.add_argument("--stream-name", default=DEFAULT_STREAM_NAME, help="Kinesis stream name")

    # Synthetic options
    parser.add_argument(
        "--scenario",
        choices=["normal", "traffic_spike", "error_burst", "latency_spike"],
        default="normal",
        help="Synthetic scenario mode",
    )
    parser.add_argument("--rate", type=int, default=10, help="Synthetic generation rate (records/sec)")
    parser.add_argument("--duration-seconds", type=int, default=60, help="Synthetic run duration")
    parser.add_argument(
        "--start-time",
        type=str,
        default=None,
        help="Optional synthetic first record timestamp, e.g. 2026-04-13T00:00:00Z",
    )
    parser.add_argument(
        "--time-step-seconds",
        type=float,
        default=60.0,
        help="Synthetic timestamp increment per generated record when --start-time is set",
    )

    # Dataset options
    parser.add_argument("--dataset-path", type=str, help="Path to dataset file")
    parser.add_argument("--dataset-format", choices=["csv", "jsonl", "json"], help="Dataset format")
    parser.add_argument("--replay-rate", type=int, default=5, help="Replay rate (records/sec)")
    parser.add_argument("--loop", action="store_true", help="Replay dataset in a loop")
    parser.add_argument(
        "--max-records",
        type=int,
        default=None,
        help="Optional cap on emitted records for equal-size experiments.",
    )

    # Column mapping
    parser.add_argument("--timestamp-col", type=str, default=None)
    parser.add_argument("--endpoint-col", type=str, default=None)
    parser.add_argument("--status-col", type=str, default=None)
    parser.add_argument("--latency-col", type=str, default=None)
    parser.add_argument("--ip-col", type=str, default=None)
    parser.add_argument("--service-col", type=str, default=None)
    parser.add_argument("--default-service", type=str, default="svc-replay")

    return parser


def main() -> int:
    args = build_parser().parse_args()

    publisher = KinesisPublisher(stream_name=args.stream_name)

    if args.mode == "synthetic":
        source_iter = synthetic_stream(
            rate=args.rate,
            duration_seconds=args.duration_seconds,
            scenario=args.scenario,
            start_time=args.start_time,
            time_step_seconds=args.time_step_seconds,
            max_records=args.max_records,
        )
        print(
            f"[INFO] Starting synthetic producer | stream={args.stream_name} | "
            f"region={AWS_REGION} | scenario={args.scenario} | "
            f"rate={args.rate}/sec | duration={args.duration_seconds}s | "
            f"start_time={args.start_time or 'now'} | time_step={args.time_step_seconds}s | "
            f"max_records={args.max_records or 'rate*duration'}"
        )

    else:
        if not args.dataset_path or not args.dataset_format:
            print("[ERROR] --dataset-path and --dataset-format are required in dataset mode.", file=sys.stderr)
            return 1

        dataset_path = Path(args.dataset_path)
        if not dataset_path.exists():
            print(f"[ERROR] Dataset path does not exist: {dataset_path}", file=sys.stderr)
            return 1

        source_iter = dataset_stream(
            dataset_path=dataset_path,
            dataset_format=args.dataset_format,
            replay_rate=args.replay_rate,
            loop=args.loop,
            max_records=args.max_records,
            timestamp_col=args.timestamp_col,
            endpoint_col=args.endpoint_col,
            status_col=args.status_col,
            latency_col=args.latency_col,
            ip_col=args.ip_col,
            service_col=args.service_col,
            default_service=args.default_service,
        )
        print(
            f"[INFO] Starting dataset replay | stream={args.stream_name} | "
            f"region={AWS_REGION} | dataset={dataset_path} | "
            f"format={args.dataset_format} | replay_rate={args.replay_rate}/sec | loop={args.loop} | "
            f"max_records={args.max_records or 'all'}"
        )

    sent_total = 0
    batch_start = time.time()

    try:
        for batch in chunked(source_iter, KINESIS_BATCH_SIZE):
            publisher.publish_records(batch)
            sent_total += len(batch)

            now = time.time()
            if now - batch_start >= 5:
                print(f"[INFO] Records sent so far: {sent_total}")
                batch_start = now

    except KeyboardInterrupt:
        print("\n[INFO] Stopped by user.")
    except Exception as e:
        print(f"[ERROR] Producer crashed: {e}", file=sys.stderr)
        return 1

    print(f"[INFO] Finished. Total records sent: {sent_total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
