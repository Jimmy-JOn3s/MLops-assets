#!/usr/bin/env bash
set -euo pipefail

STREAM_NAME="${STREAM_NAME:-st126118-mlops-stream}"
REPLAY_RATE="${REPLAY_RATE:-50}"
RECORDS="${RECORDS:-12000}"
DATASET_PATH="${DATASET_PATH:-datasets/nasa_replay_12000.csv}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

python3 "${PROJECT_ROOT}/ec2/training/prepare_nasa_replay.py" \
  --records "${RECORDS}" \
  --output "${DATASET_PATH}" \
  --start-time "2026-04-15T00:00:00Z" \
  --span-days 7

python3 "${PROJECT_ROOT}/ec2/producer/ec2-producer.py" \
  --mode dataset \
  --stream-name "${STREAM_NAME}" \
  --dataset-path "${DATASET_PATH}" \
  --dataset-format csv \
  --timestamp-col timestamp \
  --endpoint-col endpoint \
  --status-col status_code \
  --latency-col latency_ms \
  --ip-col ip_address \
  --service-col service_id \
  --replay-rate "${REPLAY_RATE}" \
  --max-records "${RECORDS}" \
  --default-service public-nasa-web
