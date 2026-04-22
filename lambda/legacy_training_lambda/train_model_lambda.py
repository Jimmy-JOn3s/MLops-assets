import os
import json
import tempfile
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List

import boto3
import joblib
from sklearn.ensemble import IsolationForest

s3 = boto3.client("s3")
cloudwatch = boto3.client("cloudwatch")

BUCKET_NAME = os.environ["BUCKET_NAME"]
CURATED_PREFIX = os.environ.get("CURATED_PREFIX", "curated/")
MODELS_PREFIX = os.environ.get("MODELS_PREFIX", "models/")
LOOKBACK_DAYS = int(os.environ.get("LOOKBACK_DAYS", "7"))
METRIC_NAMESPACE = os.environ.get("METRIC_NAMESPACE", "LogAnomalyDetection")

N_ESTIMATORS = int(os.environ.get("N_ESTIMATORS", "100"))
CONTAMINATION = float(os.environ.get("CONTAMINATION", "0.05"))
RANDOM_STATE = int(os.environ.get("RANDOM_STATE", "42"))


def put_metric(name: str, value: float, unit: str = "Count") -> None:
    cloudwatch.put_metric_data(
        Namespace=METRIC_NAMESPACE,
        MetricData=[
            {
                "MetricName": name,
                "Value": value,
                "Unit": unit,
            }
        ],
    )


def list_all_s3_keys(prefix: str) -> List[str]:
    paginator = s3.get_paginator("list_objects_v2")
    pages = paginator.paginate(Bucket=BUCKET_NAME, Prefix=prefix)

    keys: List[str] = []
    for page in pages:
        for item in page.get("Contents", []):
            keys.append(item["Key"])
    return keys


def parse_iso_ts(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(timezone.utc)


def within_lookback(window_start: str, lookback_days: int) -> bool:
    dt = parse_iso_ts(window_start)
    cutoff = datetime.now(timezone.utc) - timedelta(days=lookback_days)
    return dt >= cutoff


def load_curated_rows() -> List[Dict[str, Any]]:
    keys = list_all_s3_keys(CURATED_PREFIX)
    rows: List[Dict[str, Any]] = []

    for key in keys:
        try:
            obj = s3.get_object(Bucket=BUCKET_NAME, Key=key)
            row = json.loads(obj["Body"].read().decode("utf-8"))

            if "window_start" not in row:
                continue

            if not within_lookback(row["window_start"], LOOKBACK_DAYS):
                continue

            rows.append(row)
        except Exception:
            continue

    return rows


def build_feature_matrix(rows: List[Dict[str, Any]]) -> List[List[float]]:
    X: List[List[float]] = []
    for r in rows:
        X.append([
            float(r["request_count"]),
            float(r["error_rate_4xx"]),
            float(r["error_rate_5xx"]),
            float(r["avg_latency_ms"]),
            float(r["unique_ip_count"]),
            float(r["hour_of_day"]),
            float(r["day_of_week"]),
        ])
    return X


def save_model_to_s3(model, model_filename: str) -> str:
    model_key = f"{MODELS_PREFIX}{model_filename}"

    with tempfile.NamedTemporaryFile(suffix=".joblib") as tmp:
        joblib.dump(model, tmp.name)
        tmp.seek(0)
        s3.upload_file(tmp.name, BUCKET_NAME, model_key)

    return model_key


def write_latest_json(model_filename: str, training_rows: int) -> None:
    latest_payload = {
        "current_model": model_filename,
        "trained_on_days": LOOKBACK_DAYS,
        "feature_set_version": "v1",
        "num_training_rows": training_rows,
        "updated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }

    s3.put_object(
        Bucket=BUCKET_NAME,
        Key=f"{MODELS_PREFIX}latest.json",
        Body=json.dumps(latest_payload, indent=2).encode("utf-8"),
        ContentType="application/json",
    )


def lambda_handler(event, context):
    try:
        rows = load_curated_rows()

        if len(rows) < 20:
            return {
                "statusCode": 400,
                "message": f"Not enough curated rows for training. Found {len(rows)} row(s)."
            }

        X = build_feature_matrix(rows)

        model = IsolationForest(
            n_estimators=N_ESTIMATORS,
            contamination=CONTAMINATION,
            random_state=RANDOM_STATE,
        )
        model.fit(X)

        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S")
        model_filename = f"isolation_forest_{ts}.joblib"
        model_key = save_model_to_s3(model, model_filename)

        write_latest_json(model_filename, len(rows))

        put_metric("TrainingRuns", 1)
        put_metric("TrainingRowCount", len(rows))

        return {
            "statusCode": 200,
            "message": "Model trained successfully",
            "model_key": model_key,
            "model_filename": model_filename,
            "training_rows": len(rows),
        }

    except Exception as exc:
        put_metric("TrainingFailures", 1)
        return {
            "statusCode": 500,
            "error": str(exc),
        }