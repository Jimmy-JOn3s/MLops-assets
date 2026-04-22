#!/usr/bin/env bash
set -euo pipefail

STREAM_NAME="${STREAM_NAME:-st126118-mlops-stream}"
RATE="${RATE:-50}"
RECORDS_PER_DAY="${RECORDS_PER_DAY:-1714}"
TIME_STEP_SECONDS="${TIME_STEP_SECONDS:-50.4}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

run_day() {
  local label="$1"
  local scenario="$2"
  local start_time="$3"

  echo "== ${label}: ${scenario} | ${RECORDS_PER_DAY} records | start ${start_time} =="
  python3 "${PROJECT_ROOT}/ec2/producer/ec2-producer.py" \
    --mode synthetic \
    --stream-name "${STREAM_NAME}" \
    --scenario "${scenario}" \
    --rate "${RATE}" \
    --duration-seconds 999999 \
    --max-records "${RECORDS_PER_DAY}" \
    --start-time "${start_time}" \
    --time-step-seconds "${TIME_STEP_SECONDS}"
}

run_day "Day 1" "normal" "2026-04-15T00:00:00Z"
run_day "Day 2" "traffic_spike" "2026-04-16T00:00:00Z"
run_day "Day 3" "normal" "2026-04-17T00:00:00Z"
run_day "Day 4" "latency_spike" "2026-04-18T00:00:00Z"
run_day "Day 5" "normal" "2026-04-19T00:00:00Z"
run_day "Day 6" "error_burst" "2026-04-20T00:00:00Z"
run_day "Day 7" "normal" "2026-04-21T00:00:00Z"

echo "Done. Approx total records: $((RECORDS_PER_DAY * 7))"
