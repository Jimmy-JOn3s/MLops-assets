# Real-Time Log Anomaly Detection with Rolling Model Retraining

This repository contains the code for a cloud-native data engineering and MLOps project that detects anomalies from streaming log data.

The final system uses a hybrid architecture:

- Event-driven ingestion: EC2 Producer -> Kinesis Data Stream -> Lambda -> S3 `raw/` and `curated/`
- Scheduled ML lifecycle: EC2 training/inference scripts -> S3 `models/`, `anomalies/`, `drift/`, `plots/`, and `status/`
- Observability: CloudWatch dashboard and alarms, Streamlit ML dashboard, Grafana + Prometheus EC2 monitoring

![Final Architecture](docs/diagrams/new_architecture.jpeg)

## Repository Layout

```text
ec2/
  producer/
    ec2-producer.py
      Main producer for synthetic logs and dataset replay into Kinesis.

    producer.py
      Older producer version kept for reference.

  training/
    train_model_ec2.py
      Trains Isolation Forest, trains comparison models, writes model registry metadata,
      drift baseline, and training status to S3.

    run_inference.py
      Loads the latest model, scores curated windows, writes anomaly and drift evidence.

    generate_ml_plots.py
      Generates ML plots used by the dashboard and report.

    ml_dashboard.py
      Streamlit ML dashboard.

    prepare_nasa_replay.py
      Prepares NASA HTTP access-log replay data for the producer.

    evaluate_experiment_models.py
      Compares model outputs across experiments.

    evaluate_synthetic_labels.py
      Computes synthetic pseudo-label metrics for controlled experiments.

    save_experiment_snapshot.py
      Saves experiment summary/evidence snapshots.

lambda/
  stream_processor/
    stream_processor_lambda.py
      Main Kinesis-triggered Lambda. Validates logs, writes raw events,
      and creates one-minute curated feature windows.

    stream_processor_v2.py
      Alternative/newer stream processor version.

    stream_and_load.py
      Helper/older stream loading code.

  legacy_training_lambda/
    train_model_lambda.py
      Legacy Lambda training attempt. ML was moved to EC2 because scikit-learn
      dependencies exceeded practical Lambda package/layer limits.

sh/
  producer/
    run_low_cost_producer.sh
      Runs low-rate synthetic producer for dashboard demo traffic.

  experiments/
    run_week_synthetic_logs.sh
      Generates seven days of synthetic logs.

    run_12k_synthetic_experiment.sh
      Generates the controlled 12k synthetic experiment.

    run_12k_nasa_replay.sh
      Prepares and replays NASA data.

  ops/
    install_mlops_crons.sh
      Installs EC2 cron jobs for inference, training, and plot refresh.

terraform/
  main.tf
  variables.tf
  outputs.tf
  terraform.tfvars.example
  .terraform.lock.hcl
    Terraform for CloudWatch dashboard, SNS notifications, and pipeline alarms.

docs/
  diagrams/
    Architecture and workflow diagrams.

  screenshots/
    Important dashboard and AWS evidence screenshots for project review.
```

## Main AWS Resources

- S3 bucket: `st126118-mlops-project-bucket`
- Kinesis stream: `st126118-mlops-stream`
- Stream processor Lambda: `mlops-processor-lambda`
- Custom CloudWatch namespace: `MLOpsProject`

## Model Lifecycle

The production model is Isolation Forest. Local Outlier Factor is used as a comparison baseline.

Training writes:

- `models/isolation_forest_<timestamp>.joblib`
- `models/latest.json`
- `models/baseline.json`
- `models/model_comparison.json`
- `status/training_latest.json`

Inference writes:

- `anomalies/`
- `drift/`
- `status/inference_latest.json`
- `inference_state/last_processed_keys.json`

## Design Diagrams and Dashboard Evidence

The repository includes architecture and workflow diagrams under `docs/diagrams/`:

```text
docs/diagrams/
  new_architecture.jpeg
  stream_processor_lambda.png
  rolling_7_day_retraining.png
  ec2_inference_and_drift_detection.png
  drift_detection_logic.png
  unsupervised_model_comparison_selection.png
  synthetic_vs_realworld_data.png
  5vs_mapping.png
  well_architected_framework.png
```

The repository also includes selected dashboard and AWS evidence screenshots under `docs/screenshots/`:

```text
docs/screenshots/
  cloudwatch_dashboard.png
  streamlit_overview.png
  streamlit_model_comparison.png
  streamlit_experiment_comparison.png
  streamlit_ml_plots.png
  grafana_prometheus_ec2.png
  cron_schedule.png
  s3_data_lake.png
  s3_model_registry.png
  lambda_processor_evidence.png
```

These screenshots are included because the project requirement asks for source code, data pipeline, model training, and deployment evidence. They show the implemented pipeline, deployed dashboards, S3 evidence layers, Lambda processing, cron scheduling, and EC2 infrastructure monitoring.

## Dashboard Hosting Note

The Streamlit ML dashboard and Grafana + Prometheus dashboard are hosted on the model-training EC2 instance in AWS Learner Lab.

Learner Lab sessions are temporary. When the lab session stops or reaches its runtime limit, the EC2 instances stop and the public dashboard URLs stop responding until the lab is restarted and the services are brought back up.

Expected live dashboard services:

- Streamlit ML dashboard: port `8501` on the model-training EC2 public IP.
- Grafana dashboard: port `3000` on the model-training EC2 public IP.
- Prometheus: port `9090` on the model-training EC2 public IP.

Because of this Learner Lab limitation, the repository includes screenshots as persistent evidence even when the live EC2-hosted dashboards are offline.

## Notes

Generated reports, slides, zip files, Terraform state, and real `terraform.tfvars` are ignored by Git. The repo tracks source code, shell scripts, Terraform configuration, this README, selected architecture/workflow diagrams, and selected dashboard/evidence screenshots.
