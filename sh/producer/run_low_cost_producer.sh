#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

STREAM_NAME="${STREAM_NAME:-st126118-mlops-stream}"
RATE="${RATE:-5}"
DURATION_SECONDS="${DURATION_SECONDS:-300}"
SCENARIO="${SCENARIO:-normal}"

python3 "${PROJECT_ROOT}/ec2/producer/ec2-producer.py" \
  --mode synthetic \
  --stream-name "${STREAM_NAME}" \
  --scenario "${SCENARIO}" \
  --rate "${RATE}" \
  --duration-seconds "${DURATION_SECONDS}"
