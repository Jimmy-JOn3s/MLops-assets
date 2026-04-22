#!/usr/bin/env python3
from __future__ import annotations

import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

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

ANOMALY_DATES = {
    "2026-04-16": "traffic_spike",
    "2026-04-18": "latency_spike",
    "2026-04-20": "error_burst",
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
    return [r for r in records if r.get("service_id") != "public-nasa-web"]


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
        date_key = dt.strftime("%Y-%m-%d")
        rows.append({
            "window_start": window_start,
            "request_count": request_count,
            "error_rate_4xx": error_4xx / request_count if request_count else 0.0,
            "error_rate_5xx": error_5xx / request_count if request_count else 0.0,
            "avg_latency_ms": sum(latencies) / request_count if request_count else 0.0,
            "unique_ip_count": len({str(item.get("ip_address", "")) for item in items}),
            "hour_of_day": dt.hour,
            "day_of_week": dt.weekday(),
            "label": 1 if date_key in ANOMALY_DATES else 0,
            "scenario_label": ANOMALY_DATES.get(date_key, "normal"),
        })
    return sorted(rows, key=lambda row: row["window_start"])


def build_matrix(rows: List[Dict[str, Any]]) -> np.ndarray:
    return np.array([[float(row[col]) for col in FEATURE_COLUMNS] for row in rows], dtype=float)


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
        raise RuntimeError("Need isolation_forest and lof model artifacts")
    return artifacts


def load_model(model_key: str):
    local = Path("/tmp") / Path(model_key).name
    s3.download_file(BUCKET_NAME, model_key, str(local))
    return joblib.load(local)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = (tp + tn) / len(y_true) if len(y_true) else 0.0
    return {
        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "accuracy": accuracy,
    }


def main() -> int:
    print("[INFO] Loading synthetic raw records")
    records = load_raw_records()
    rows = build_feature_rows(records)
    X = build_matrix(rows)
    y_true = np.array([int(row["label"]) for row in rows], dtype=int)
    artifacts = model_artifacts()
    results: Dict[str, Any] = {
        "updated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "label_definition": {
            "positive_class": "windows on injected scenario days",
            "anomaly_dates": ANOMALY_DATES,
            "note": "Scenario-derived synthetic labels, not real operational labels.",
        },
        "raw_records": len(records),
        "feature_windows": len(rows),
        "positive_windows": int(np.sum(y_true == 1)),
        "negative_windows": int(np.sum(y_true == 0)),
        "models": {},
    }

    for model_name, model_key in artifacts.items():
        model = load_model(model_key)
        raw_pred = model.predict(X)
        y_pred = np.where(raw_pred == -1, 1, 0)
        model_result = metrics(y_true, y_pred)
        model_result["model_key"] = model_key
        model_result["predicted_anomalies"] = int(np.sum(y_pred == 1))
        results["models"][model_name] = model_result
        print(model_name, model_result)

    write_json(f"{EXPERIMENTS_PREFIX}synthetic/label_metrics.json", results)
    print(f"[INFO] Wrote s3://{BUCKET_NAME}/{EXPERIMENTS_PREFIX}synthetic/label_metrics.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
