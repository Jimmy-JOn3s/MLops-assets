#!/usr/bin/env python3
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import boto3
import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import SGDOneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM


FEATURE_COLUMNS = [
    "request_count",
    "error_rate_4xx",
    "error_rate_5xx",
    "avg_latency_ms",
    "unique_ip_count",
    "hour_of_day",
    "day_of_week",
]

METRIC_NAMESPACE = "MLOpsProject"
STATUS_PREFIX = "status/"
S3_READ_WORKERS = int(os.environ.get("S3_READ_WORKERS", "32"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train anomaly model from curated S3 feature rows.")
    parser.add_argument("--bucket", default=os.environ.get("BUCKET_NAME", "st126118-mlops-project-bucket"))
    parser.add_argument("--curated-prefix", default=os.environ.get("CURATED_PREFIX", "curated/"))
    parser.add_argument("--models-prefix", default=os.environ.get("MODELS_PREFIX", "models/"))
    parser.add_argument("--lookback-days", type=int, default=int(os.environ.get("LOOKBACK_DAYS", "7")))
    parser.add_argument(
        "--model",
        choices=["isolation_forest", "lof", "one_class_svm", "sgd_one_class_svm"],
        default="isolation_forest",
        help="Model to train. Use isolation_forest by default for EC2 t3.small.",
    )
    parser.add_argument("--contamination", type=float, default=0.05)
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--min-rows", type=int, default=20)
    parser.add_argument("--region", default=os.environ.get("AWS_REGION", "us-east-1"))
    parser.add_argument("--local-output", default="/tmp/mlops_model.joblib")
    parser.add_argument(
        "--update-latest",
        action="store_true",
        help="Update models/latest.json to point at this trained model.",
    )
    parser.add_argument(
        "--compare-models",
        action="store_true",
        help="Train and score all supported models, then write models/model_comparison.json.",
    )
    parser.add_argument(
        "--train-all-models",
        action="store_true",
        help="Train, score, and save all comparison models. Isolation Forest remains latest unless --model changes it.",
    )
    return parser.parse_args()


def parse_ts(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def list_s3_keys(s3, bucket: str, prefix: str) -> List[str]:
    paginator = s3.get_paginator("list_objects_v2")
    keys: List[str] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith(".json"):
                keys.append(key)
    return keys


def load_curated_rows(s3, bucket: str, prefix: str, lookback_days: int) -> Tuple[List[Dict[str, Any]], int]:
    cutoff = datetime.now(timezone.utc) - timedelta(days=lookback_days)
    rows_by_window: Dict[str, Dict[str, Any]] = {}
    duplicate_count = 0
    keys = sorted(list_s3_keys(s3, bucket, prefix))

    def load_one(key: str) -> Optional[Dict[str, Any]]:
        try:
            obj = s3.get_object(Bucket=bucket, Key=key)
            row = json.loads(obj["Body"].read().decode("utf-8"))
            window_start = row.get("window_start")
            if not window_start:
                return None
            if parse_ts(window_start) < cutoff:
                return None
            if not all(col in row for col in FEATURE_COLUMNS):
                return None
            row["_source_key"] = key
            return row
        except Exception as exc:
            print(f"[WARN] Skipping {key}: {exc}")
            return None

    with ThreadPoolExecutor(max_workers=S3_READ_WORKERS) as executor:
        for row in executor.map(load_one, keys):
            if not row:
                continue
            window_start = row["window_start"]
            if window_start in rows_by_window:
                duplicate_count += 1
            rows_by_window[window_start] = row

    rows = sorted(rows_by_window.values(), key=lambda item: item["window_start"])
    return rows, duplicate_count


def build_feature_matrix(rows: List[Dict[str, Any]]) -> np.ndarray:
    return np.array([[float(row[col]) for col in FEATURE_COLUMNS] for row in rows], dtype=float)


def build_model(model_name: str, args: argparse.Namespace):
    if model_name == "isolation_forest":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", IsolationForest(
                n_estimators=args.n_estimators,
                contamination=args.contamination,
                random_state=args.random_state,
                n_jobs=-1,
            )),
        ])

    if model_name == "lof":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", LocalOutlierFactor(
                n_neighbors=20,
                contamination=args.contamination,
                novelty=True,
                n_jobs=-1,
            )),
        ])

    if model_name == "one_class_svm":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", OneClassSVM(
                kernel="rbf",
                gamma="scale",
                nu=args.contamination,
            )),
        ])

    if model_name == "sgd_one_class_svm":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", SGDOneClassSVM(
                nu=args.contamination,
                random_state=args.random_state,
            )),
        ])

    raise ValueError(f"Unsupported model: {model_name}")


def score_model(model, X: np.ndarray) -> Dict[str, Any]:
    predictions = model.predict(X)
    anomaly_count = int(np.sum(predictions == -1))
    score_stats: Dict[str, Any] = {}

    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        score_stats = {
            "score_min": float(np.min(scores)),
            "score_mean": float(np.mean(scores)),
            "score_max": float(np.max(scores)),
        }

    return {
        "rows_scored": int(len(X)),
        "anomaly_count": anomaly_count,
        "anomaly_rate": float(anomaly_count / len(X)) if len(X) else 0.0,
        **score_stats,
    }


def save_model_artifact(model, args: argparse.Namespace, model_name: str, ts: str) -> Dict[str, str]:
    model_filename = f"{model_name}_{ts}.joblib"
    model_key = f"{args.models_prefix}{model_filename}"
    local_output = Path(f"/tmp/{model_filename}")
    joblib.dump(model, local_output)
    s3 = boto3.client("s3", region_name=args.region)
    s3.upload_file(str(local_output), args.bucket, model_key)
    return {
        "model_filename": model_filename,
        "model_key": model_key,
    }


def compare_models(args: argparse.Namespace, X: np.ndarray, ts: str) -> Dict[str, Any]:
    comparison: Dict[str, Any] = {
        "updated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "feature_columns": FEATURE_COLUMNS,
        "models": {},
    }
    for model_name in ["isolation_forest", "lof", "sgd_one_class_svm"]:
        print(f"[INFO] Comparing model={model_name}")
        model = build_model(model_name, args)
        model.fit(X)
        model_result = score_model(model, X)
        if args.train_all_models:
            artifact = save_model_artifact(model, args, model_name, ts)
            model_result.update(artifact)
            print(f"[INFO] Uploaded comparison model to s3://{args.bucket}/{artifact['model_key']}")
        comparison["models"][model_name] = model_result

    return comparison


def save_json_to_s3(s3, bucket: str, key: str, payload: Dict[str, Any]) -> None:
    s3.put_object(
        Bucket=bucket,
        Key=key,
        Body=json.dumps(payload, indent=2).encode("utf-8"),
        ContentType="application/json",
    )


def put_metric(cloudwatch, name: str, value: float, unit: str = "Count") -> None:
    cloudwatch.put_metric_data(
        Namespace=METRIC_NAMESPACE,
        MetricData=[{"MetricName": name, "Value": value, "Unit": unit}],
    )


def main() -> int:
    started_at = time.time()
    args = parse_args()
    s3 = boto3.client("s3", region_name=args.region)
    cloudwatch = boto3.client("cloudwatch", region_name=args.region)
    put_metric(cloudwatch, "TrainingRunStarted", 1)

    print(f"[INFO] Loading curated rows from s3://{args.bucket}/{args.curated_prefix}")
    rows, duplicate_count = load_curated_rows(s3, args.bucket, args.curated_prefix, args.lookback_days)
    print(f"[INFO] Found {len(rows)} unique curated window(s) inside {args.lookback_days} day lookback")
    print(f"[INFO] Deduplicated {duplicate_count} duplicate curated row(s) by window_start")

    if len(rows) < args.min_rows:
        print(f"[ERROR] Not enough data to train. Need {args.min_rows}, found {len(rows)}")
        put_metric(cloudwatch, "TrainingRunFailed", 1)
        save_json_to_s3(s3, args.bucket, f"{STATUS_PREFIX}training_latest.json", {
            "status": "failed",
            "reason": "not_enough_data",
            "rows_found": len(rows),
            "min_rows": args.min_rows,
            "updated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        })
        return 1

    X = build_feature_matrix(rows)
    print(f"[INFO] Training {args.model} on matrix shape={X.shape}")

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S")
    model = build_model(args.model, args)
    model.fit(X)

    if args.compare_models or args.train_all_models:
        comparison = compare_models(args, X, ts)
        save_json_to_s3(s3, args.bucket, f"{args.models_prefix}model_comparison.json", comparison)
        print(f"[INFO] Updated s3://{args.bucket}/{args.models_prefix}model_comparison.json")

    model_filename = f"{args.model}_{ts}.joblib"
    model_key = f"{args.models_prefix}{model_filename}"
    local_output = Path(args.local_output)

    joblib.dump(model, local_output)
    s3.upload_file(str(local_output), args.bucket, model_key)
    print(f"[INFO] Uploaded model to s3://{args.bucket}/{model_key}")

    latest_payload = {
        "current_model": model_filename,
        "model_key": model_key,
        "model_type": args.model,
        "trained_on_days": args.lookback_days,
        "num_training_rows": len(rows),
        "deduplicated_rows": duplicate_count,
        "feature_columns": FEATURE_COLUMNS,
        "contamination": args.contamination,
        "updated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }

    if args.update_latest:
        save_json_to_s3(s3, args.bucket, f"{args.models_prefix}latest.json", latest_payload)
        print(f"[INFO] Updated s3://{args.bucket}/{args.models_prefix}latest.json")
    else:
        print("[INFO] Did not update latest.json. Re-run with --update-latest when ready.")

    baseline = {
        "feature_columns": FEATURE_COLUMNS,
        "request_count": {"mean": float(np.mean(X[:, 0])), "std": float(np.std(X[:, 0]))},
        "avg_latency_ms": {"mean": float(np.mean(X[:, 3])), "std": float(np.std(X[:, 3]))},
        "error_rate_5xx": {"mean": float(np.mean(X[:, 2])), "std": float(np.std(X[:, 2]))},
        "updated_at": latest_payload["updated_at"],
    }
    save_json_to_s3(s3, args.bucket, f"{args.models_prefix}baseline.json", baseline)
    print(f"[INFO] Updated s3://{args.bucket}/{args.models_prefix}baseline.json")

    duration = time.time() - started_at
    put_metric(cloudwatch, "TrainingRunSucceeded", 1)
    put_metric(cloudwatch, "TrainingDurationSeconds", duration, "Seconds")
    put_metric(cloudwatch, "TrainingRows", len(rows))
    save_json_to_s3(s3, args.bucket, f"{STATUS_PREFIX}training_latest.json", {
        "status": "succeeded",
        "model_key": model_key,
        "model_type": args.model,
        "rows": len(rows),
        "deduplicated_rows": duplicate_count,
        "duration_seconds": duration,
        "comparison_written": bool(args.compare_models or args.train_all_models),
        "trained_all_models": bool(args.train_all_models),
        "updated_latest": bool(args.update_latest),
        "updated_at": latest_payload["updated_at"],
    })
    print(f"[INFO] Updated s3://{args.bucket}/{STATUS_PREFIX}training_latest.json")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
