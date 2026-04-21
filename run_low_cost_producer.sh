#!/usr/bin/env bash
set -euo pipefail

STREAM_NAME="${STREAM_NAME:-st126118-mlops-stream}"
RATE="${RATE:-5}"
DURATION_SECONDS="${DURATION_SECONDS:-300}"
SCENARIO="${SCENARIO:-normal}"

cd /home/ec2-user

python3 ec2-producer.py \
  --mode synthetic \
  --stream-name "${STREAM_NAME}" \
  --scenario "${SCENARIO}" \
  --rate "${RATE}" \
  --duration-seconds "${DURATION_SECONDS}"
