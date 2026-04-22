#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

STREAM_NAME="${STREAM_NAME:-st126118-mlops-stream}"
RATE="${RATE:-20}"
DURATION_SECONDS="${DURATION_SECONDS:-180}"
TIME_STEP_SECONDS="${TIME_STEP_SECONDS:-10}"

run_day() {
  local label="$1"
  local scenario="$2"
  local start_time="$3"

  echo "== ${label}: ${scenario} starting at ${start_time} =="
  python3 "${PROJECT_ROOT}/ec2/producer/ec2-producer.py" \
    --mode synthetic \
    --stream-name "${STREAM_NAME}" \
    --scenario "${scenario}" \
    --rate "${RATE}" \
    --duration-seconds "${DURATION_SECONDS}" \
    --start-time "${start_time}" \
    --time-step-seconds "${TIME_STEP_SECONDS}"
}

run_day "Wednesday" "normal" "2026-04-15T00:00:00Z"
run_day "Thursday" "traffic_spike" "2026-04-16T00:00:00Z"
run_day "Friday" "normal" "2026-04-17T00:00:00Z"
run_day "Saturday" "latency_spike" "2026-04-18T00:00:00Z"
run_day "Sunday" "normal" "2026-04-19T00:00:00Z"
run_day "Monday" "error_burst" "2026-04-20T00:00:00Z"
run_day "Tuesday" "normal" "2026-04-21T00:00:00Z"
