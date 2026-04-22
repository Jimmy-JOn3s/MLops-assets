import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import List, Dict, Any, Optional, Set, Tuple

import boto3
import joblib
import numpy as np

BUCKET_NAME = "st126118-mlops-project-bucket"
AWS_REGION = os.environ.get("AWS_REGION", "us-east-1")
CURATED_PREFIX = "curated/"
MODELS_PREFIX = "models/"
ANOMALIES_PREFIX = "anomalies/"
STATE_KEY = "inference_state/last_processed_keys.json"
DRIFT_Z_THRESHOLD = 3.0
LOOKBACK_DAYS = int(os.environ.get("LOOKBACK_DAYS", "7"))
METRIC_NAMESPACE = "MLOpsProject"
STATUS_PREFIX = "status/"
S3_READ_WORKERS = int(os.environ.get("S3_READ_WORKERS", "32"))

s3 = boto3.client("s3", region_name=AWS_REGION)
cloudwatch = boto3.client("cloudwatch", region_name=AWS_REGION)

DEFAULT_FEATURES = [
    "request_count",
    "error_rate_4xx",
    "error_rate_5xx",
    "avg_latency_ms",
    "unique_ip_count",
    "hour_of_day",
    "day_of_week",
]

DRIFT_FEATURES = [
    "request_count",
    "avg_latency_ms",
    "error_rate_5xx",
]


def list_s3_keys(prefix: str) -> List[str]:
    paginator = s3.get_paginator("list_objects_v2")
    pages = paginator.paginate(Bucket=BUCKET_NAME, Prefix=prefix)
    keys = []
    for page in pages:
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith(".json"):
                keys.append(key)
    return keys


def read_json(key: str) -> Dict[str, Any]:
    obj = s3.get_object(Bucket=BUCKET_NAME, Key=key)
    return json.loads(obj["Body"].read().decode("utf-8"))


def write_json(key: str, payload: Any) -> None:
    s3.put_object(
        Bucket=BUCKET_NAME,
        Key=key,
        Body=json.dumps(payload, indent=2).encode("utf-8"),
        ContentType="application/json",
    )


def parse_ts(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def put_metric(name: str, value: float, unit: str = "Count") -> None:
    cloudwatch.put_metric_data(
        Namespace=METRIC_NAMESPACE,
        MetricData=[{"MetricName": name, "Value": value, "Unit": unit}],
    )


def load_state() -> Set[str]:
    try:
        payload = read_json(STATE_KEY)
        return set(payload.get("processed_keys", []))
    except Exception:
        return set()


def save_state(processed_keys: Set[str]) -> None:
    write_json(STATE_KEY, {"processed_keys": sorted(processed_keys)})


def load_model():
    latest = read_json(f"{MODELS_PREFIX}latest.json")
    model_filename = latest.get("current_model")
    model_key = latest.get("model_key")
    if not model_key:
        if not model_filename:
            raise ValueError("models/latest.json must contain current_model or model_key")
        model_key = f"{MODELS_PREFIX}{model_filename}"

    local_path = "/tmp/current_model.joblib"
    s3.download_file(BUCKET_NAME, model_key, local_path)
    return joblib.load(local_path), latest, model_key


def load_baseline() -> Dict[str, Any]:
    try:
        return read_json(f"{MODELS_PREFIX}baseline.json")
    except Exception as exc:
        print(f"Baseline not available, drift detection disabled: {exc}")
        return {}


def get_features(latest_meta: Dict[str, Any]) -> List[str]:
    return latest_meta.get("feature_columns") or DEFAULT_FEATURES


def build_vector(row: Dict[str, Any], features: List[str]) -> np.ndarray:
    missing = [feature for feature in features if feature not in row]
    if missing:
        raise ValueError(f"Missing feature(s): {missing}")
    return np.array([[float(row[f]) for f in features]])


def anomaly_output_key(window_start: str) -> str:
    dt = datetime.fromisoformat(window_start.replace("Z", "+00:00")).astimezone(timezone.utc)
    return (
        f"{ANOMALIES_PREFIX}year={dt.year}/month={dt.month:02d}/day={dt.day:02d}/"
        f"{dt.strftime('%H%M%S')}_{dt.strftime('%Y%m%dT%H%M%S')}.json"
    )


def drift_output_key(window_start: str) -> str:
    dt = datetime.fromisoformat(window_start.replace("Z", "+00:00")).astimezone(timezone.utc)
    return (
        f"drift/year={dt.year}/month={dt.month:02d}/day={dt.day:02d}/"
        f"{dt.strftime('%H%M%S')}_{dt.strftime('%Y%m%dT%H%M%S')}.json"
    )


def detect_drift(row: Dict[str, Any], baseline: Dict[str, Any]) -> Dict[str, Any]:
    drift_features: Dict[str, Any] = {}

    for feature in DRIFT_FEATURES:
        stats = baseline.get(feature)
        if not stats:
            continue

        mean = float(stats.get("mean", 0.0))
        std = float(stats.get("std", 0.0))
        value = float(row.get(feature, 0.0))

        if std <= 0:
            z_score = 0.0 if value == mean else float("inf")
        else:
            z_score = abs(value - mean) / std

        if z_score >= DRIFT_Z_THRESHOLD:
            drift_features[feature] = {
                "value": value,
                "baseline_mean": mean,
                "baseline_std": std,
                "z_score": z_score,
            }

    return {
        "is_drift": bool(drift_features),
        "threshold": DRIFT_Z_THRESHOLD,
        "features": drift_features,
    }


def load_new_unique_rows(new_keys: List[str]) -> Tuple[List[Tuple[str, Dict[str, Any]]], Set[str], int, int]:
    cutoff = datetime.now(timezone.utc) - timedelta(days=LOOKBACK_DAYS)
    rows_by_window: Dict[str, Tuple[str, Dict[str, Any]]] = {}
    seen_keys: Set[str] = set()
    skipped_old = 0
    duplicate_windows = 0

    def load_one(key: str) -> Tuple[str, Optional[Dict[str, Any]], str]:
        try:
            row = read_json(key)
            window_start = row.get("window_start")
            if not window_start:
                return key, None, "seen"

            if parse_ts(window_start) < cutoff:
                return key, None, "old"

            return key, row, "row"
        except Exception as exc:
            print(f"Failed loading {key}: {exc}")
            return key, None, "failed"

    with ThreadPoolExecutor(max_workers=S3_READ_WORKERS) as executor:
        for key, row, status in executor.map(load_one, sorted(new_keys)):
            if status in {"seen", "old", "row"}:
                seen_keys.add(key)
            if status == "old":
                skipped_old += 1
            if not row:
                continue
            window_start = row["window_start"]
            if window_start in rows_by_window:
                duplicate_windows += 1
            rows_by_window[window_start] = (key, row)

    rows = sorted(rows_by_window.values(), key=lambda item: item[1]["window_start"])
    return rows, seen_keys, skipped_old, duplicate_windows


def main():
    started_at = time.time()
    put_metric("InferenceRunStarted", 1)
    processed_keys = load_state()
    all_curated_keys = list_s3_keys(CURATED_PREFIX)
    new_keys = [k for k in all_curated_keys if k not in processed_keys]

    if not new_keys:
        print("No new curated files to score.")
        put_metric("InferenceRunSucceeded", 1)
        put_metric("InferenceFilesScored", 0)
        write_json(f"{STATUS_PREFIX}inference_latest.json", {
            "status": "succeeded",
            "message": "no_new_curated_files",
            "files_scored": 0,
            "updated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        })
        return

    rows_to_score, keys_seen, skipped_old, duplicate_windows = load_new_unique_rows(new_keys)
    if not rows_to_score:
        processed_keys.update(keys_seen)
        save_state(processed_keys)
        print("No recent unique curated windows to score.")
        put_metric("InferenceRunSucceeded", 1)
        put_metric("InferenceFilesScored", 0)
        write_json(f"{STATUS_PREFIX}inference_latest.json", {
            "status": "succeeded",
            "message": "no_recent_unique_curated_windows",
            "new_files_seen": len(new_keys),
            "skipped_old_files": skipped_old,
            "duplicate_windows": duplicate_windows,
            "files_scored": 0,
            "updated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        })
        return

    model, latest_meta, model_key = load_model()
    baseline = load_baseline()
    features = get_features(latest_meta)
    print(f"Loaded model: {model_key}")
    print(f"Model type: {latest_meta.get('model_type', 'unknown')}")
    print(f"Features: {features}")

    anomaly_count = 0
    drift_count = 0
    scored_count = 0

    for key, row in rows_to_score:
        try:
            X = build_vector(row, features)
            drift = detect_drift(row, baseline)

            pred = int(model.predict(X)[0])
            scored_count += 1

            score = None
            if hasattr(model, "decision_function"):
                score = float(model.decision_function(X)[0])

            if pred == -1:
                out = {
                    "source_curated_key": key,
                    "window_start": row["window_start"],
                    "features": row,
                    "prediction": "anomaly",
                    "prediction_value": pred,
                    "score": score,
                    "model_name": latest_meta.get("current_model"),
                    "model_key": model_key,
                    "model_type": latest_meta.get("model_type", "isolation_forest"),
                    "drift": drift,
                    "scored_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                }
                out_key = anomaly_output_key(row["window_start"])
                write_json(out_key, out)
                anomaly_count += 1
                print(f"Anomaly written: {out_key}")

            if drift["is_drift"]:
                drift_out = {
                    "source_curated_key": key,
                    "window_start": row["window_start"],
                    "features": row,
                    "drift": drift,
                    "model_key": model_key,
                    "model_type": latest_meta.get("model_type", "isolation_forest"),
                    "scored_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                }
                write_json(drift_output_key(row["window_start"]), drift_out)
                drift_count += 1

        except Exception as e:
            print(f"Failed on {key}: {e}")

    processed_keys.update(keys_seen)
    save_state(processed_keys)
    duration = time.time() - started_at
    summary = {
        "scored_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "model_key": model_key,
        "model_type": latest_meta.get("model_type", "unknown"),
        "new_files_seen": len(new_keys),
        "recent_unique_windows_seen": len(rows_to_score),
        "skipped_old_files": skipped_old,
        "duplicate_windows": duplicate_windows,
        "lookback_days": LOOKBACK_DAYS,
        "files_scored": scored_count,
        "anomalies": anomaly_count,
        "drift_events": drift_count,
        "drift_features": DRIFT_FEATURES,
        "drift_z_threshold": DRIFT_Z_THRESHOLD,
        "features": features,
        "duration_seconds": duration,
    }
    write_json(f"{ANOMALIES_PREFIX}latest_inference_summary.json", summary)
    write_json(f"{STATUS_PREFIX}inference_latest.json", {
        "status": "succeeded",
        "model_key": model_key,
        "new_files_seen": len(new_keys),
        "recent_unique_windows_seen": len(rows_to_score),
        "skipped_old_files": skipped_old,
        "duplicate_windows": duplicate_windows,
        "files_scored": scored_count,
        "anomalies": anomaly_count,
        "drift_events": drift_count,
        "duration_seconds": duration,
        "updated_at": summary["scored_at"],
    })
    put_metric("InferenceRunSucceeded", 1)
    put_metric("InferenceDurationSeconds", duration, "Seconds")
    put_metric("InferenceFilesScored", scored_count)
    put_metric("AnomaliesDetected", anomaly_count)
    put_metric("DriftEventsDetected", drift_count)
    print(
        f"Done. New files seen: {len(new_keys)}, recent unique windows: {len(rows_to_score)}, "
        f"skipped_old: {skipped_old}, duplicate_windows: {duplicate_windows}, "
        f"scored: {scored_count}, anomalies: {anomaly_count}, drift_events: {drift_count}"
    )
    print(f"Summary written: {ANOMALIES_PREFIX}latest_inference_summary.json")


if __name__ == "__main__":
    main()
