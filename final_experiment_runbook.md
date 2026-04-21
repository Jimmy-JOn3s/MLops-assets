# Final Clean Experiment Runbook

Use this after the AWS lab session is active and both EC2 instances are reachable.

## 1. Deploy Updated ML Scripts

From local machine:

```bash
cd "/Users/waiyanaung/Documents/Jan 2026/MLOPS/Project"

scp -i /Users/waiyanaung/Downloads/st126118-ec2-key-20032026.pem \
  -o StrictHostKeyChecking=no \
  ec2/train_model_ec2.py ec2/run_inference.py ec2/generate_ml_plots.py ec2/ml_dashboard.py \
  ec2-user@23.23.189.209:/home/ec2-user/mlops-training/
```

## 2. Clear Old ML Output Evidence

This keeps the final dashboard from mixing old experiments with the clean final run.

```bash
aws s3 rm s3://st126118-mlops-project-bucket/anomalies/ --recursive --region us-east-1
aws s3 rm s3://st126118-mlops-project-bucket/drift/ --recursive --region us-east-1
aws s3 rm s3://st126118-mlops-project-bucket/inference_state/ --recursive --region us-east-1
```

Optional, only if the curated layer is too messy and you want a fully clean data lake:

```bash
aws s3 rm s3://st126118-mlops-project-bucket/curated/ --recursive --region us-east-1
aws s3 rm s3://st126118-mlops-project-bucket/raw/ --recursive --region us-east-1
```

## 3. Run Controlled 7-Day Synthetic Data

On producer EC2:

```bash
ssh -i /Users/waiyanaung/Downloads/st126118-ec2-key-20032026.pem \
  -o StrictHostKeyChecking=no \
  ec2-user@54.144.232.222

cd /home/ec2-user
RATE=5 DURATION_SECONDS=90 TIME_STEP_SECONDS=60 ./run_week_synthetic_logs.sh
```

This produces a controlled weekly dataset with mostly normal traffic plus selected anomaly days.

## 4. Train Production Model and Comparison Models

On training EC2:

```bash
ssh -i /Users/waiyanaung/Downloads/st126118-ec2-key-20032026.pem \
  -o StrictHostKeyChecking=no \
  ec2-user@23.23.189.209

cd /home/ec2-user/mlops-training
AWS_REGION=us-east-1 python3 train_model_ec2.py \
  --model isolation_forest \
  --contamination 0.02 \
  --train-all-models \
  --update-latest
```

Expected outputs:

```text
models/latest.json
models/baseline.json
models/model_comparison.json
models/isolation_forest_<timestamp>.joblib
models/lof_<timestamp>.joblib
models/sgd_one_class_svm_<timestamp>.joblib
status/training_latest.json
```

## 5. Run Inference

```bash
AWS_REGION=us-east-1 LOOKBACK_DAYS=7 python3 run_inference.py
```

Expected outputs:

```text
anomalies/
drift/
anomalies/latest_inference_summary.json
status/inference_latest.json
inference_state/last_processed_keys.json
```

## 6. Generate Plots

```bash
AWS_REGION=us-east-1 python3 generate_ml_plots.py
```

Expected outputs:

```text
plots/weekly_request_count_over_time.png
plots/weekly_latency_over_time.png
plots/weekly_error_rate_5xx_over_time.png
plots/weekly_unique_ip_count_over_time.png
plots/weekly_anomaly_score_over_time.png
plots/monthly_request_count_over_time.png
plots/monthly_latency_over_time.png
plots/monthly_error_rate_5xx_over_time.png
plots/monthly_unique_ip_count_over_time.png
plots/monthly_anomaly_score_over_time.png
plots/model_comparison.png
plots/plot_summary.json
```

## 7. Restart Streamlit Dashboard

```bash
cd /home/ec2-user/mlops-training
pkill -f streamlit || true
nohup python3 -m streamlit run ml_dashboard.py \
  --server.address 0.0.0.0 \
  --server.port 8501 \
  > logs/ml_dashboard.log 2>&1 < /dev/null &
```

Open:

```text
http://23.23.189.209:8501
```

## 8. Screenshot Checklist

Capture:

- S3 bucket root showing `raw/`, `curated/`, `models/`, `anomalies/`, `drift/`, `plots/`
- `models/latest.json`
- `models/model_comparison.json`
- one anomaly JSON
- one drift JSON
- CloudWatch dashboard
- Streamlit overview tab
- Streamlit model comparison tab
- Streamlit weekly plots tab
- Streamlit monthly plots tab

## Public Dataset Replay Note

The producer supports public dataset replay, but no public dataset file is currently present on the producer EC2.

Use a small dataset first. The public dataset does not need the exact same schema because the producer maps missing values with defaults, but most public web logs do not include `latency_ms` or `service_id`. Synthetic data remains the controlled primary experiment.
