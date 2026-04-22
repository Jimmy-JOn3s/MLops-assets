#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import boto3


DEFAULT_BUCKET = "st126118-mlops-project-bucket"
DEFAULT_REGION = "us-east-1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Snapshot current ML run outputs under experiments/<name>/")
    parser.add_argument("--experiment", required=True, choices=["synthetic", "nasa"])
    parser.add_argument("--bucket", default=DEFAULT_BUCKET)
    parser.add_argument("--region", default=DEFAULT_REGION)
    parser.add_argument("--records", type=int, default=12000)
    parser.add_argument("--description", default="")
    parser.add_argument(
        "--mode",
        default="inference",
        choices=["training_and_inference", "inference"],
        help="Whether this experiment included model training or only inference against current latest model.",
    )
    return parser.parse_args()


def s3_client(region: str):
    return boto3.client("s3", region_name=region)


def read_json(s3, bucket: str, key: str) -> Optional[Dict[str, Any]]:
    try:
        obj = s3.get_object(Bucket=bucket, Key=key)
        return json.loads(obj["Body"].read().decode("utf-8"))
    except Exception:
        return None


def write_json(s3, bucket: str, key: str, payload: Dict[str, Any]) -> None:
    s3.put_object(
        Bucket=bucket,
        Key=key,
        Body=json.dumps(payload, indent=2).encode("utf-8"),
        ContentType="application/json",
    )


def copy_if_exists(s3, bucket: str, source: str, dest: str) -> bool:
    try:
        s3.copy_object(
            Bucket=bucket,
            CopySource={"Bucket": bucket, "Key": source},
            Key=dest,
        )
        return True
    except Exception:
        return False


def list_keys(s3, bucket: str, prefix: str) -> List[str]:
    paginator = s3.get_paginator("list_objects_v2")
    keys: List[str] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            keys.append(obj["Key"])
    return keys


def main() -> int:
    args = parse_args()
    s3 = s3_client(args.region)
    base = f"experiments/{args.experiment}/"

    latest_model = read_json(s3, args.bucket, "models/latest.json") or {}
    model_comparison = read_json(s3, args.bucket, "models/model_comparison.json") or {}
    training_status = read_json(s3, args.bucket, "status/training_latest.json") or {}
    inference_status = read_json(s3, args.bucket, "status/inference_latest.json") or {}
    inference_summary = read_json(s3, args.bucket, "anomalies/latest_inference_summary.json") or {}
    plot_summary = read_json(s3, args.bucket, "plots/plot_summary.json") or {}

    summary = {
        "experiment": args.experiment,
        "description": args.description,
        "mode": args.mode,
        "input_records": args.records,
        "saved_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "latest_model": latest_model,
        "model_comparison": model_comparison,
        "training_status": training_status,
        "inference_status": inference_status,
        "inference_summary": inference_summary,
        "plot_summary": plot_summary,
        "key_metrics": {
            "files_scored": inference_summary.get("files_scored", 0),
            "recent_unique_windows_seen": inference_summary.get("recent_unique_windows_seen", 0),
            "anomalies": inference_summary.get("anomalies", 0),
            "drift_events": inference_summary.get("drift_events", 0),
            "duplicate_windows": inference_summary.get("duplicate_windows", 0),
            "model_type": latest_model.get("model_type", "unknown"),
            "training_rows": latest_model.get("num_training_rows", 0),
            "contamination": latest_model.get("contamination"),
        },
    }

    write_json(s3, args.bucket, f"{base}summary.json", summary)
    write_json(s3, args.bucket, f"{base}model_comparison.json", model_comparison)
    write_json(s3, args.bucket, f"{base}latest.json", latest_model)
    write_json(s3, args.bucket, f"{base}training_status.json", training_status)
    write_json(s3, args.bucket, f"{base}inference_status.json", inference_status)
    write_json(s3, args.bucket, f"{base}plot_summary.json", plot_summary)

    copied_plots: List[str] = []
    for key in list_keys(s3, args.bucket, "plots/"):
        if key.endswith(".png"):
            dest = f"{base}plots/{key.split('/')[-1]}"
            if copy_if_exists(s3, args.bucket, key, dest):
                copied_plots.append(dest)

    summary["copied_plots"] = copied_plots
    write_json(s3, args.bucket, f"{base}summary.json", summary)

    print(f"[INFO] Saved experiment snapshot: s3://{args.bucket}/{base}summary.json")
    print(f"[INFO] Copied {len(copied_plots)} plot file(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
