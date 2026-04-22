#!/usr/bin/env python3
from __future__ import annotations

import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import boto3
import joblib
import numpy as np


BUCKET_NAME = os.environ.get("BUCKET_NAME", "st126118-mlops-project-bucket")
AWS_REGION = os.environ.get("AWS_REGION", "us-east-1")
RAW_PREFIX = os.environ.get("RAW_PREFIX", "raw/")
EXPERIMENTS_PREFIX = os.environ.get("EXPERIMENTS_PREFIX", "experiments/")
S3_READ_WORKERS = int(os.environ.get("S3_READ_WORKERS", "48"))

FEATURE_COLUMNS = [
    "request_count",
    "error_rate_4xx",
    "error_rate_5xx",
    "avg_latency_ms",
    "unique_ip_count",
    "hour_of_day",
    "day_of_week",
]

DATASETS = {
    "synthetic": {
        "label": "Synthetic controlled",
        "service_id": None,
    },
    "nasa": {
        "label": "NASA HTTP replay",
        "service_id": "public-nasa-web",
    },
}

s3 = boto3.client("s3", region_name=AWS_REGION)


def parse_ts(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def minute_bucket(ts: str) -> str:
    dt = parse_ts(ts).replace(second=0, microsecond=0)
    return dt.isoformat().replace("+00:00", "Z")


def list_json_keys(prefix: str) -> List[str]:
    paginator = s3.get_paginator("list_objects_v2")
    keys: List[str] = []
    for page in paginator.paginate(Bucket=BUCKET_NAME, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith(".json"):
                keys.append(key)
    return keys


def read_json(key: str) -> Optional[Any]:
    try:
        obj = s3.get_object(Bucket=BUCKET_NAME, Key=key)
        return json.loads(obj["Body"].read().decode("utf-8"))
    except Exception as exc:
        print(f"[WARN] Skipping {key}: {exc}")
        return None


def write_json(key: str, payload: Dict[str, Any]) -> None:
    s3.put_object(
        Bucket=BUCKET_NAME,
        Key=key,
        Body=json.dumps(payload, indent=2).encode("utf-8"),
        ContentType="application/json",
    )


def load_raw_records() -> List[Dict[str, Any]]:
    keys = list_json_keys(RAW_PREFIX)
    records: List[Dict[str, Any]] = []

    def load_one(key: str) -> List[Dict[str, Any]]:
        payload = read_json(key)
        if isinstance(payload, list):
            return [item for item in payload if isinstance(item, dict)]
        if isinstance(payload, dict):
            return [payload]
        return []

    with ThreadPoolExecutor(max_workers=S3_READ_WORKERS) as executor:
        for batch in executor.map(load_one, keys):
            records.extend(batch)
    return records


def dataset_for_record(record: Dict[str, Any]) -> str:
    if record.get("service_id") == DATASETS["nasa"]["service_id"]:
        return "nasa"
    return "synthetic"


def build_feature_rows(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for record in records:
        try:
            grouped[minute_bucket(str(record["timestamp"]))].append(record)
        except Exception:
            continue

    rows: List[Dict[str, Any]] = []
    for window_start, items in grouped.items():
        status_codes = [int(item.get("status_code", 200)) for item in items]
        latencies = [float(item.get("latency_ms", 0.0)) for item in items]
        request_count = len(items)
        error_4xx = sum(1 for code in status_codes if 400 <= code < 500)
        error_5xx = sum(1 for code in status_codes if 500 <= code < 600)
        dt = parse_ts(window_start)
        rows.append({
            "window_start": window_start,
            "request_count": request_count,
            "error_rate_4xx": error_4xx / request_count if request_count else 0.0,
            "error_rate_5xx": error_5xx / request_count if request_count else 0.0,
            "avg_latency_ms": sum(latencies) / request_count if request_count else 0.0,
            "unique_ip_count": len({str(item.get("ip_address", "")) for item in items}),
            "hour_of_day": dt.hour,
            "day_of_week": dt.weekday(),
        })

    return sorted(rows, key=lambda row: row["window_start"])


def build_matrix(rows: List[Dict[str, Any]]) -> np.ndarray:
    return np.array([[float(row[col]) for col in FEATURE_COLUMNS] for row in rows], dtype=float)


def load_model(model_key: str):
    local = Path("/tmp") / Path(model_key).name
    s3.download_file(BUCKET_NAME, model_key, str(local))
    return joblib.load(local)


def model_artifacts() -> Dict[str, str]:
    comparison = read_json("experiments/synthetic/model_comparison.json")
    if not comparison:
        comparison = read_json("models/model_comparison.json")
    models = (comparison or {}).get("models", {})
    artifacts: Dict[str, str] = {}
    for model_name in ["isolation_forest", "lof"]:
        model_key = models.get(model_name, {}).get("model_key")
        if model_key:
            artifacts[model_name] = model_key
    if len(artifacts) < 2:
        raise RuntimeError("Need isolation_forest and lof model_key values in model_comparison.json")
    return artifacts


def score_model(model, X: np.ndarray) -> Dict[str, Any]:
    predictions = model.predict(X)
    anomaly_count = int(np.sum(predictions == -1))
    result: Dict[str, Any] = {
        "rows_scored": int(len(X)),
        "anomaly_count": anomaly_count,
        "anomaly_rate": float(anomaly_count / len(X)) if len(X) else 0.0,
    }
    if hasattr(model, "decision_function") and len(X):
        scores = model.decision_function(X)
        result.update({
            "score_min": float(np.min(scores)),
            "score_mean": float(np.mean(scores)),
            "score_max": float(np.max(scores)),
        })
    return result


def main() -> int:
    print("[INFO] Loading raw records from S3")
    raw_records = load_raw_records()
    split_records: Dict[str, List[Dict[str, Any]]] = {"synthetic": [], "nasa": []}
    for record in raw_records:
        split_records[dataset_for_record(record)].append(record)

    artifacts = model_artifacts()
    models = {name: load_model(key) for name, key in artifacts.items()}

    output: Dict[str, Any] = {
        "updated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "feature_columns": FEATURE_COLUMNS,
        "model_artifacts": artifacts,
        "datasets": {},
    }

    for dataset_name, records in split_records.items():
        rows = build_feature_rows(records)
        X = build_matrix(rows)
        dataset_result = {
            "label": DATASETS[dataset_name]["label"],
            "raw_records": len(records),
            "feature_windows": len(rows),
            "models": {},
        }
        for model_name, model in models.items():
            dataset_result["models"][model_name] = score_model(model, X)
        output["datasets"][dataset_name] = dataset_result
        write_json(f"{EXPERIMENTS_PREFIX}{dataset_name}/model_results.json", dataset_result)
        print(f"[INFO] {dataset_name}: {len(records)} records, {len(rows)} windows")

    write_json(f"{EXPERIMENTS_PREFIX}model_comparison_by_dataset.json", output)
    print(f"[INFO] Wrote s3://{BUCKET_NAME}/{EXPERIMENTS_PREFIX}model_comparison_by_dataset.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
