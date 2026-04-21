import os
import json
import base64
from datetime import datetime, timezone
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import boto3
import joblib

s3 = boto3.client("s3")
cloudwatch = boto3.client("cloudwatch")

BUCKET_NAME = os.environ["BUCKET_NAME"]
METRIC_NAMESPACE = os.environ.get("METRIC_NAMESPACE", "LogAnomalyDetection")

# cache model between invocations
model = None

REQUIRED_FIELDS = {
    "timestamp": str,
    "endpoint": str,
    "status_code": (int, float, str),
    "latency_ms": (int, float, str),
    "ip_address": str,
    "service_id": str,
}


# =========================
# MODEL LOADING
# =========================
def load_model():
    global model

    if model is not None:
        return model

    obj = s3.get_object(Bucket=BUCKET_NAME, Key="models/latest.json")
    latest = json.loads(obj["Body"].read())

    model_key = f"models/{latest['current_model']}"

    s3.download_file(BUCKET_NAME, model_key, "/tmp/model.joblib")
    model = joblib.load("/tmp/model.joblib")

    return model


# =========================
# METRICS
# =========================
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


# =========================
# HELPERS
# =========================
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


# =========================
# FEATURE ENGINEERING
# =========================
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


# =========================
# MAIN HANDLER
# =========================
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

        except Exception:
            rejected_records += 1

    now_utc = datetime.now(timezone.utc)

    raw_key = (
        f"raw/year={now_utc.year}/month={now_utc.month:02d}/day={now_utc.day:02d}/"
        f"{now_utc.strftime('%H%M%S')}_{context.aws_request_id}.json"
    )
    write_json_to_s3(raw_key, raw_rows)

    put_metric("ProcessedRecords", processed_records)
    put_metric("RejectedRecords", rejected_records)

    windows_written = 0
    anomaly_count = 0

    # LOAD MODEL ONCE
    try:
        model_instance = load_model()
    except Exception as e:
        model_instance = None
        print("Model load failed:", str(e))

    for window_start, rows in grouped_by_minute.items():
        feature_row = build_feature_row(window_start, rows)
        dt = parse_iso_ts(window_start)

        # write curated
        curated_key = (
            f"curated/year={dt.year}/month={dt.month:02d}/day={dt.day:02d}/"
            f"{dt.strftime('%H%M')}_{context.aws_request_id}.json"
        )
        write_json_to_s3(curated_key, feature_row)
        windows_written += 1

        # =========================
        # ANOMALY DETECTION
        # =========================
        if model_instance:
            X = [[
                feature_row["request_count"],
                feature_row["error_rate_4xx"],
                feature_row["error_rate_5xx"],
                feature_row["avg_latency_ms"],
                feature_row["unique_ip_count"],
                feature_row["hour_of_day"],
                feature_row["day_of_week"],
            ]]

            try:
                pred = model_instance.predict(X)[0]

                if pred == -1:
                    anomaly_key = (
                        f"anomalies/year={dt.year}/month={dt.month:02d}/day={dt.day:02d}/"
                        f"{dt.strftime('%H%M')}_{context.aws_request_id}.json"
                    )

                    write_json_to_s3(anomaly_key, {
                        "window_start": window_start,
                        "features": feature_row,
                        "prediction": "anomaly"
                    })

                    anomaly_count += 1

            except Exception as e:
                print("Prediction error:", str(e))

    if windows_written:
        put_metric("CuratedWindowsWritten", windows_written)

    if anomaly_count:
        put_metric("AnomalyDetected", anomaly_count)

    return {
        "statusCode": 200,
        "processed_records": processed_records,
        "rejected_records": rejected_records,
        "curated_windows_written": windows_written,
        "anomalies_detected": anomaly_count,
    }