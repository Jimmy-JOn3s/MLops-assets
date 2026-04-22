import os
import json
import base64
from io import BytesIO
from datetime import datetime, timezone
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import boto3

# Optional import: if not available, inference is skipped
try:
    import joblib
    JOBLIB_AVAILABLE = True
except ImportError:
    joblib = None
    JOBLIB_AVAILABLE = False

s3 = boto3.client("s3")
sns = boto3.client("sns")
cloudwatch = boto3.client("cloudwatch")

BUCKET_NAME = os.environ["BUCKET_NAME"]
SNS_TOPIC_ARN = os.environ.get("SNS_TOPIC_ARN", "")
MODEL_LATEST_KEY = os.environ.get("MODEL_LATEST_KEY", "models/latest.json")
ANOMALY_THRESHOLD = float(os.environ.get("ANOMALY_THRESHOLD", "0.65"))
METRIC_NAMESPACE = os.environ.get("METRIC_NAMESPACE", "LogAnomalyDetection")

REQUIRED_FIELDS = {
    "timestamp": str,
    "endpoint": str,
    "status_code": (int, float, str),
    "latency_ms": (int, float, str),
    "ip_address": str,
    "service_id": str,
}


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


def parse_iso_ts(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(timezone.utc)


def to_minute_bucket(ts: str) -> str:
    dt = parse_iso_ts(ts)
    minute_dt = dt.replace(second=0, microsecond=0)
    return minute_dt.isoformat().replace("+00:00", "Z")


def validate_record(record: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
    for field, expected_type in REQUIRED_FIELDS.items():
        if field not in record:
            return False, f"Missing field: {field}"
        if not isinstance(record[field], expected_type):
            return False, f"Invalid type for {field}"

    try:
        parse_iso_ts(str(record["timestamp"]))
        int(record["status_code"])
        float(record["latency_ms"])
    except Exception as exc:
        return False, f"Field conversion failed: {exc}"

    return True, None


def write_json_to_s3(key: str, payload: Any) -> None:
    s3.put_object(
        Bucket=BUCKET_NAME,
        Key=key,
        Body=json.dumps(payload).encode("utf-8"),
        ContentType="application/json",
    )


def load_latest_model():
    """
    Return trained model if available.
    Return None if:
    - joblib is not installed
    - latest.json does not exist
    - model file does not exist
    - any loading error occurs
    """
    if not JOBLIB_AVAILABLE:
        print("joblib not available in Lambda package; skipping inference.")
        return None

    try:
        latest_obj = s3.get_object(Bucket=BUCKET_NAME, Key=MODEL_LATEST_KEY)
        latest_meta = json.loads(latest_obj["Body"].read().decode("utf-8"))

        current_model_name = latest_meta["current_model"]
        model_key = f"models/{current_model_name}"

        model_obj = s3.get_object(Bucket=BUCKET_NAME, Key=model_key)
        model_bytes = model_obj["Body"].read()

        return joblib.load(BytesIO(model_bytes))
    except Exception as exc:
        print(f"No usable model found yet; skipping inference. Reason: {exc}")
        return None


def build_feature_row(window_start: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    request_count = len(rows)
    status_codes = [int(r["status_code"]) for r in rows]
    latencies = [float(r["latency_ms"]) for r in rows]
    unique_ips = len({r["ip_address"] for r in rows})

    error_4xx = sum(1 for code in status_codes if 400 <= code < 500)
    error_5xx = sum(1 for code in status_codes if 500 <= code < 600)

    dt = parse_iso_ts(window_start)

    return {
        "window_start": window_start,
        "request_count": request_count,
        "error_rate_4xx": error_4xx / request_count if request_count else 0.0,
        "error_rate_5xx": error_5xx / request_count if request_count else 0.0,
        "avg_latency_ms": sum(latencies) / request_count if request_count else 0.0,
        "unique_ip_count": unique_ips,
        "hour_of_day": dt.hour,
        "day_of_week": dt.weekday(),
    }


def score_window(model, feature_row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if model is None:
        return None

    features = [[
        feature_row["request_count"],
        feature_row["error_rate_4xx"],
        feature_row["error_rate_5xx"],
        feature_row["avg_latency_ms"],
        feature_row["unique_ip_count"],
        feature_row["hour_of_day"],
        feature_row["day_of_week"],
    ]]

    try:
        normal_score = float(model.decision_function(features)[0])
        anomaly_score = -normal_score

        return {
            **feature_row,
            "anomaly_score": anomaly_score,
            "threshold": ANOMALY_THRESHOLD,
            "is_anomaly": anomaly_score > ANOMALY_THRESHOLD,
        }
    except Exception as exc:
        print(f"Model scoring failed; skipping inference for this window. Reason: {exc}")
        return None


def send_sns_alert(result: Dict[str, Any]) -> None:
    if not SNS_TOPIC_ARN:
        print("SNS_TOPIC_ARN not set; skipping SNS alert.")
        return

    subject = "Log anomaly detected"
    message = (
        "An anomaly was detected in the streaming log pipeline.\n\n"
        f"Window start: {result['window_start']}\n"
        f"Anomaly score: {result['anomaly_score']:.6f}\n"
        f"Threshold: {result['threshold']}\n"
        f"Request count: {result['request_count']}\n"
        f"4xx rate: {result['error_rate_4xx']:.4f}\n"
        f"5xx rate: {result['error_rate_5xx']:.4f}\n"
        f"Avg latency: {result['avg_latency_ms']:.2f}\n"
        f"Unique IPs: {result['unique_ip_count']}\n"
    )

    sns.publish(
        TopicArn=SNS_TOPIC_ARN,
        Subject=subject,
        Message=message,
    )


def lambda_handler(event, context):
    processed_records = 0
    rejected_records = 0

    raw_rows: List[Dict[str, Any]] = []
    grouped_by_minute: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for event_record in event.get("Records", []):
        try:
            encoded_payload = event_record["kinesis"]["data"]
            decoded_payload = base64.b64decode(encoded_payload).decode("utf-8")
            record = json.loads(decoded_payload)

            is_valid, reason = validate_record(record)
            if not is_valid:
                rejected_records += 1
                continue

            record["status_code"] = int(record["status_code"])
            record["latency_ms"] = float(record["latency_ms"])

            processed_records += 1
            raw_rows.append(record)

            bucket_key = to_minute_bucket(record["timestamp"])
            grouped_by_minute[bucket_key].append(record)

        except Exception as exc:
            print(f"Record processing failed: {exc}")
            rejected_records += 1

    now_utc = datetime.now(timezone.utc)

    raw_key = (
        f"raw/year={now_utc.year}/month={now_utc.month:02d}/day={now_utc.day:02d}/"
        f"{now_utc.strftime('%H%M%S')}_{context.aws_request_id}.json"
    )
    write_json_to_s3(raw_key, raw_rows)

    put_metric("ProcessedRecords", processed_records)
    put_metric("RejectedRecords", rejected_records)

    model = load_latest_model()

    windows_written = 0
    anomalies_found = 0
    scored_windows = 0

    for window_start, rows in grouped_by_minute.items():
        feature_row = build_feature_row(window_start, rows)
        dt = parse_iso_ts(window_start)

        curated_key = (
            f"curated/year={dt.year}/month={dt.month:02d}/day={dt.day:02d}/"
            f"{dt.strftime('%H%M')}_{context.aws_request_id}.json"
        )
        write_json_to_s3(curated_key, feature_row)
        windows_written += 1

        scored = score_window(model, feature_row)
        if scored is not None:
            scored_windows += 1

            anomaly_key = (
                f"anomalies/year={dt.year}/month={dt.month:02d}/day={dt.day:02d}/"
                f"{dt.strftime('%H%M')}_{context.aws_request_id}.json"
            )
            write_json_to_s3(anomaly_key, scored)

            put_metric("AnomalyScore", scored["anomaly_score"], unit="None")

            if scored["is_anomaly"]:
                anomalies_found += 1
                put_metric("AnomalyCount", 1)
                send_sns_alert(scored)

    if windows_written:
        put_metric("CuratedWindowsWritten", windows_written)

    return {
        "statusCode": 200,
        "processed_records": processed_records,
        "rejected_records": rejected_records,
        "curated_windows_written": windows_written,
        "scored_windows": scored_windows,
        "anomalies_found": anomalies_found,
        "model_loaded": model is not None,
        "joblib_available": JOBLIB_AVAILABLE,
    }