#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/ec2-user/mlops-training}"
PYTHON_BIN="${PYTHON_BIN:-/usr/bin/python3}"
AWS_REGION="${AWS_REGION:-us-east-1}"

mkdir -p "${PROJECT_DIR}/logs"

tmp_cron="$(mktemp)"
crontab -l 2>/dev/null | grep -v "MLOPS_PROJECT_CRON" > "${tmp_cron}" || true

cat >> "${tmp_cron}" <<EOF
# MLOPS_PROJECT_CRON: score new curated windows every 2 minutes
*/2 * * * * cd ${PROJECT_DIR} && AWS_REGION=${AWS_REGION} S3_READ_WORKERS=48 ${PYTHON_BIN} ec2/training/run_inference.py >> logs/inference_cron.log 2>&1

# MLOPS_PROJECT_CRON: retrain all comparison models daily with rolling 7-day data
0 1 * * * cd ${PROJECT_DIR} && AWS_REGION=${AWS_REGION} S3_READ_WORKERS=48 ${PYTHON_BIN} ec2/training/train_model_ec2.py --model isolation_forest --contamination 0.02 --train-all-models --update-latest >> logs/training_cron.log 2>&1

# MLOPS_PROJECT_CRON: refresh report/demo plots every 10 minutes
*/10 * * * * cd ${PROJECT_DIR} && AWS_REGION=${AWS_REGION} S3_READ_WORKERS=48 ${PYTHON_BIN} ec2/training/generate_ml_plots.py >> logs/plots_cron.log 2>&1
EOF

crontab "${tmp_cron}"
rm -f "${tmp_cron}"

echo "Installed MLOps cron jobs for ${PROJECT_DIR}"
echo
crontab -l | grep -A2 -B1 "MLOPS_PROJECT_CRON" || true
