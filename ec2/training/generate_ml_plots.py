#!/usr/bin/env python3
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import boto3

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt


BUCKET_NAME = os.environ.get("BUCKET_NAME", "st126118-mlops-project-bucket")
AWS_REGION = os.environ.get("AWS_REGION", "us-east-1")
CURATED_PREFIX = os.environ.get("CURATED_PREFIX", "curated/")
ANOMALIES_PREFIX = os.environ.get("ANOMALIES_PREFIX", "anomalies/")
DRIFT_PREFIX = os.environ.get("DRIFT_PREFIX", "drift/")
MODELS_PREFIX = os.environ.get("MODELS_PREFIX", "models/")
PLOTS_PREFIX = os.environ.get("PLOTS_PREFIX", "plots/")
LOCAL_OUTPUT_DIR = Path(os.environ.get("PLOTS_OUTPUT_DIR", "mlops_plots"))
S3_READ_WORKERS = int(os.environ.get("S3_READ_WORKERS", "32"))
PLOT_WINDOWS = {
    "weekly": 7,
    "monthly": 30,
}

s3 = boto3.client("s3", region_name=AWS_REGION)


def parse_ts(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def list_json_keys(prefix: str) -> List[str]:
    paginator = s3.get_paginator("list_objects_v2")
    keys: List[str] = []
    for page in paginator.paginate(Bucket=BUCKET_NAME, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith(".json"):
                keys.append(key)
    return keys


def read_json(key: str) -> Optional[Dict[str, Any]]:
    try:
        obj = s3.get_object(Bucket=BUCKET_NAME, Key=key)
        return json.loads(obj["Body"].read().decode("utf-8"))
    except Exception as exc:
        print(f"[WARN] Skipping {key}: {exc}")
        return None


def dedupe_by_window(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows_by_window: Dict[str, Dict[str, Any]] = {}
    for row in sorted(rows, key=lambda item: item.get("_key", "")):
        window_start = row.get("window_start")
        if window_start:
            rows_by_window[window_start] = row
    return sorted(rows_by_window.values(), key=lambda row: row["_ts"])


def upload_file(path: Path, key: str) -> None:
    if path.suffix == ".png":
        s3.upload_file(
            str(path),
            BUCKET_NAME,
            key,
            ExtraArgs={"ContentType": "image/png"},
        )
    else:
        s3.upload_file(str(path), BUCKET_NAME, key)


def save_json(key: str, payload: Dict[str, Any]) -> None:
    s3.put_object(
        Bucket=BUCKET_NAME,
        Key=key,
        Body=json.dumps(payload, indent=2).encode("utf-8"),
        ContentType="application/json",
    )


def load_curated_rows() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    keys = list_json_keys(CURATED_PREFIX)

    def load_one(key: str) -> Optional[Dict[str, Any]]:
        payload = read_json(key)
        if not payload or "window_start" not in payload:
            return None
        try:
            payload["_ts"] = parse_ts(payload["window_start"])
            payload["_key"] = key
            return payload
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=S3_READ_WORKERS) as executor:
        for payload in executor.map(load_one, keys):
            if payload:
                rows.append(payload)
    return dedupe_by_window(rows)


def filter_recent_rows(rows: List[Dict[str, Any]], lookback_days: int) -> List[Dict[str, Any]]:
    cutoff = datetime.now(timezone.utc) - timedelta(days=lookback_days)
    return [row for row in rows if row["_ts"] >= cutoff]


def load_anomalies() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    keys = [key for key in list_json_keys(ANOMALIES_PREFIX) if not key.endswith("latest_inference_summary.json")]

    def load_one(key: str) -> Optional[Dict[str, Any]]:
        payload = read_json(key)
        if not payload or "window_start" not in payload:
            return None
        try:
            payload["_ts"] = parse_ts(payload["window_start"])
            payload["_key"] = key
            return payload
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=S3_READ_WORKERS) as executor:
        for payload in executor.map(load_one, keys):
            if payload:
                rows.append(payload)
    return dedupe_by_window(rows)


def load_drift_events() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    keys = list_json_keys(DRIFT_PREFIX)

    def load_one(key: str) -> Optional[Dict[str, Any]]:
        payload = read_json(key)
        if not payload or "window_start" not in payload:
            return None
        try:
            payload["_ts"] = parse_ts(payload["window_start"])
            payload["_key"] = key
            return payload
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=S3_READ_WORKERS) as executor:
        for payload in executor.map(load_one, keys):
            if payload:
                rows.append(payload)
    return dedupe_by_window(rows)


def value_at_anomaly(anomaly: Dict[str, Any], feature: str) -> Optional[float]:
    features = anomaly.get("features", {})
    try:
        return float(features[feature])
    except Exception:
        return None


def style_time_axis(ax) -> None:
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")


def plot_feature(
    rows: List[Dict[str, Any]],
    anomalies: List[Dict[str, Any]],
    drift_events: List[Dict[str, Any]],
    feature: str,
    title: str,
    ylabel: str,
    output_path: Path,
) -> None:
    times = [row["_ts"] for row in rows]
    values = [float(row.get(feature, 0.0)) for row in rows]

    fig, ax = plt.subplots(figsize=(13, 6))
    ax.plot(times, values, linewidth=1.4, label=feature)

    anomaly_points: List[Tuple[datetime, float]] = []
    for anomaly in anomalies:
        value = value_at_anomaly(anomaly, feature)
        if value is not None:
            anomaly_points.append((anomaly["_ts"], value))
    if anomaly_points:
        ax.scatter(
            [item[0] for item in anomaly_points],
            [item[1] for item in anomaly_points],
            color="red",
            s=28,
            label="anomaly",
            zorder=3,
        )

    drift_points: List[Tuple[datetime, float]] = []
    drift_keys = {event["window_start"] for event in drift_events}
    for row in rows:
        if row["window_start"] in drift_keys:
            drift_points.append((row["_ts"], float(row.get(feature, 0.0))))
    if drift_points:
        ax.scatter(
            [item[0] for item in drift_points],
            [item[1] for item in drift_points],
            color="orange",
            marker="x",
            s=38,
            label="drift",
            zorder=4,
        )

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Window start time")
    style_time_axis(ax)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_anomaly_scores(anomalies: List[Dict[str, Any]], output_path: Path) -> None:
    points = [
        (item["_ts"], float(item["score"]))
        for item in anomalies
        if item.get("score") is not None
    ]
    fig, ax = plt.subplots(figsize=(13, 6))
    if points:
        ax.plot([p[0] for p in points], [p[1] for p in points], marker="o", linewidth=1.0)
    ax.axhline(0, color="gray", linestyle="--", linewidth=1)
    ax.set_title("Anomaly Score Over Time")
    ax.set_ylabel("Decision function score")
    ax.set_xlabel("Window start time")
    ax.grid(True, alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_model_comparison(output_path: Path) -> bool:
    payload = read_json(f"{MODELS_PREFIX}model_comparison.json")
    if not payload or "models" not in payload:
        return False

    models = payload["models"]
    names = list(models.keys())
    rates = [float(models[name].get("anomaly_rate", 0.0)) for name in names]
    counts = [int(models[name].get("anomaly_count", 0)) for name in names]
    score_means = [float(models[name].get("score_mean", 0.0)) for name in names]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    colors = ["#2563eb", "#16a34a", "#f97316"][: len(names)]

    axes[0].bar(names, rates, color=colors)
    axes[0].set_title("Anomaly Rate")
    axes[0].set_ylabel("Rate")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(names, counts, color=colors)
    axes[1].set_title("Anomaly Count")
    axes[1].set_ylabel("Windows")
    axes[1].grid(axis="y", alpha=0.3)

    axes[2].bar(names, score_means, color=colors)
    axes[2].set_title("Mean Decision Score")
    axes[2].set_ylabel("Score")
    axes[2].grid(axis="y", alpha=0.3)

    for ax in axes:
        ax.set_xlabel("Model")
        ax.tick_params(axis="x", rotation=20)

    fig.suptitle("Unsupervised Model Comparison", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return True


def generate_plot_group(
    group_name: str,
    lookback_days: int,
    all_curated: List[Dict[str, Any]],
    all_anomalies: List[Dict[str, Any]],
    all_drift_events: List[Dict[str, Any]],
) -> Dict[str, Any]:
    curated = filter_recent_rows(all_curated, lookback_days)
    anomalies = filter_recent_rows(all_anomalies, lookback_days)
    drift_events = filter_recent_rows(all_drift_events, lookback_days)
    generated: List[str] = []

    if not curated:
        return {
            "lookback_days": lookback_days,
            "curated_rows": 0,
            "anomaly_records": 0,
            "drift_records": 0,
            "plots": [],
        }

    plot_specs = [
        ("request_count", f"{group_name.title()} Request Count Over Time", "Requests per minute", "request_count_over_time.png"),
        ("avg_latency_ms", f"{group_name.title()} Average Latency Over Time", "Milliseconds", "latency_over_time.png"),
        ("error_rate_5xx", f"{group_name.title()} 5xx Error Rate Over Time", "5xx error rate", "error_rate_5xx_over_time.png"),
        ("unique_ip_count", f"{group_name.title()} Unique IP Count Over Time", "Unique IPs per minute", "unique_ip_count_over_time.png"),
    ]

    for feature, title, ylabel, filename in plot_specs:
        filename = f"{group_name}_{filename}"
        path = LOCAL_OUTPUT_DIR / filename
        plot_feature(curated, anomalies, drift_events, feature, title, ylabel, path)
        generated.append(filename)

    score_path = LOCAL_OUTPUT_DIR / f"{group_name}_anomaly_score_over_time.png"
    plot_anomaly_scores(anomalies, score_path)
    generated.append(score_path.name)

    for filename in generated:
        local_path = LOCAL_OUTPUT_DIR / filename
        upload_file(local_path, f"{PLOTS_PREFIX}{filename}")
        print(f"[INFO] Uploaded s3://{BUCKET_NAME}/{PLOTS_PREFIX}{filename}")

    return {
        "lookback_days": lookback_days,
        "curated_rows": len(curated),
        "anomaly_records": len(anomalies),
        "drift_records": len(drift_events),
        "plots": [f"{PLOTS_PREFIX}{filename}" for filename in generated],
    }


def main() -> int:
    LOCAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[INFO] Loading curated rows, anomalies, and drift events from S3")
    all_curated = load_curated_rows()
    all_anomalies = load_anomalies()
    all_drift_events = load_drift_events()

    if not all_curated:
        print("[ERROR] No curated rows found. Generate logs and run the stream processor first.")
        return 1

    plot_groups: Dict[str, Any] = {}
    for group_name, lookback_days in PLOT_WINDOWS.items():
        plot_groups[group_name] = generate_plot_group(
            group_name,
            lookback_days,
            all_curated,
            all_anomalies,
            all_drift_events,
        )

    comparison_path = LOCAL_OUTPUT_DIR / "model_comparison.png"
    comparison_plots: List[str] = []
    if plot_model_comparison(comparison_path):
        upload_file(comparison_path, f"{PLOTS_PREFIX}{comparison_path.name}")
        print(f"[INFO] Uploaded s3://{BUCKET_NAME}/{PLOTS_PREFIX}{comparison_path.name}")
        comparison_plots.append(f"{PLOTS_PREFIX}{comparison_path.name}")

    summary = {
        "status": "succeeded",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "plot_groups": plot_groups,
        "comparison_plots": comparison_plots,
        "plots": [
            plot
            for group in plot_groups.values()
            for plot in group.get("plots", [])
        ] + comparison_plots,
    }
    save_json(f"{PLOTS_PREFIX}plot_summary.json", summary)
    print(f"[INFO] Updated s3://{BUCKET_NAME}/{PLOTS_PREFIX}plot_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
