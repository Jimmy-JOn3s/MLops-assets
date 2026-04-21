# Hybrid Event-Driven and Scheduled MLOps Architecture for Real-Time Log Anomaly Detection

## Final Architecture Diagram

```text
                         +----------------------+
                         |   EC2 Log Producer   |
                         | synthetic + replay   |
                         | normal/spike/error   |
                         +----------+-----------+
                                    |
                                    | JSON log events
                                    v
                         +----------------------+
                         | Amazon Kinesis       |
                         | Data Stream          |
                         | st126118-mlops-stream|
                         +----------+-----------+
                                    |
                                    | event trigger
                                    v
                         +----------------------+
                         | Stream Processor     |
                         | AWS Lambda           |
                         | mlops-processor      |
                         +----------+-----------+
                                    |
                    +---------------+---------------+
                    |                               |
                    v                               v
        +----------------------+        +----------------------+
        | S3 raw/              |        | S3 curated/          |
        | original logs        |        | 1-minute features    |
        | audit/replay layer   |        | ML input layer       |
        +----------------------+        +----------+-----------+
                                                   |
                                                   | scheduled / cron
                                                   v
                                    +------------------------------+
                                    | EC2 ML Server t3.large       |
                                    | training + inference + plots |
                                    +---------------+--------------+
                                                    |
                 +----------------------------------+----------------------------------+
                 |                                  |                                  |
                 v                                  v                                  v
   +---------------------------+      +---------------------------+      +---------------------------+
   | Training Script           |      | Inference Script          |      | Plot/Dashboard Script      |
   | train_model_ec2.py        |      | run_inference.py          |      | generate_ml_plots.py       |
   | daily rolling retraining  |      | every 2 min scoring       |      | every 10 min refresh       |
   +-------------+-------------+      +-------------+-------------+      +-------------+-------------+
                 |                                  |                                  |
                 v                                  v                                  v
   +---------------------------+      +---------------------------+      +---------------------------+
   | S3 models/                |      | S3 anomalies/             |      | S3 plots/                  |
   | latest.json               |      | anomaly evidence JSON     |      | weekly/monthly charts      |
   | baseline.json             |      +---------------------------+      | model comparison chart     |
   | model_comparison.json     |                 |                       +---------------------------+
   | *.joblib artifacts        |                 v
   +---------------------------+      +---------------------------+
                                      | S3 drift/                 |
                                      | drift evidence JSON       |
                                      +---------------------------+

                         +-----------------------------+
                         | CloudWatch Ops Dashboard    |
                         | Kinesis, Lambda, EC2, cron  |
                         | anomaly/drift custom metrics|
                         +-----------------------------+

                         +-----------------------------+
                         | Streamlit ML Dashboard      |
                         | http://23.23.189.209:8501   |
                         | model comparison + plots    |
                         | S3 evidence browser         |
                         +-----------------------------+
```

## Architecture Summary

The final system is a hybrid event-driven and scheduled MLOps pipeline.

The event-driven part handles real-time ingestion and feature generation:

```text
EC2 Producer -> Kinesis -> Lambda -> S3 raw/curated
```

The scheduled ML part handles model lifecycle, inference, drift detection, and visualization:

```text
S3 curated -> EC2 Training/Inference -> S3 models/anomalies/drift/plots
```

This architecture was selected because the ingestion and feature engineering path is lightweight and works well with AWS Lambda, while the machine learning path requires heavier Python dependencies such as scikit-learn, numpy, scipy, and joblib. Those dependencies exceeded practical Lambda packaging and layer limits, so training and inference were moved to EC2 for reliability and reproducibility.

## Component Responsibilities

| Component | Responsibility |
|---|---|
| EC2 Log Producer | Generates synthetic logs and can replay public dataset logs for testing |
| Amazon Kinesis Data Stream | Buffers and streams log events in near real time |
| Stream Processor Lambda | Consumes Kinesis events, validates logs, writes raw logs, and builds 1-minute feature windows |
| S3 `raw/` | Stores original raw log events for audit and replay |
| S3 `curated/` | Stores one-minute aggregated feature windows used by ML |
| EC2 ML Server | Runs training, inference, drift detection, plot generation, and the ML dashboard |
| S3 `models/` | Stores model artifacts and metadata such as `latest.json`, `baseline.json`, and `model_comparison.json` |
| S3 `anomalies/` | Stores anomaly detection outputs as JSON evidence |
| S3 `drift/` | Stores drift detection outputs as JSON evidence |
| S3 `plots/` | Stores report-ready weekly, monthly, and model-comparison visualizations |
| CloudWatch Dashboard | Monitors operational health of Kinesis, Lambda, EC2, cron jobs, anomaly counts, and drift counts |
| Streamlit ML Dashboard | Provides project demo dashboard for ML plots, model comparison, and S3 evidence |

## S3 Layout

```text
s3://st126118-mlops-project-bucket/
  raw/
  curated/
  models/
    latest.json
    baseline.json
    model_comparison.json
    isolation_forest_<timestamp>.joblib
    lof_<timestamp>.joblib
    sgd_one_class_svm_<timestamp>.joblib
  anomalies/
  drift/
  plots/
  status/
  inference_state/
```

## Feature Engineering

The Lambda function aggregates raw logs into one-minute windows and writes one curated feature row per completed window.

The model features are:

| Feature | Meaning |
|---|---|
| `request_count` | Number of requests in the one-minute window |
| `error_rate_4xx` | Fraction of client-side error responses |
| `error_rate_5xx` | Fraction of server-side error responses |
| `avg_latency_ms` | Average response latency in milliseconds |
| `unique_ip_count` | Number of distinct client IP addresses |
| `hour_of_day` | Hour extracted from the window start time |
| `day_of_week` | Day of week extracted from the window start time |

## Training Flow

```text
S3 curated/
  -> load rolling 7-day feature windows
  -> train Isolation Forest production model
  -> compare Isolation Forest, Local Outlier Factor, and SGD One-Class SVM
  -> write model artifacts to S3 models/
  -> update models/latest.json
  -> update models/baseline.json
  -> update models/model_comparison.json
```

Isolation Forest is used as the production model because the project does not have labeled anomaly data and the feature set is tabular. Isolation Forest is unsupervised, computationally efficient, and suitable for aggregated operational metrics.

The additional models are used for comparison:

| Model | Purpose |
|---|---|
| Isolation Forest | Production model |
| Local Outlier Factor | Density-based comparison model |
| SGD One-Class SVM | Linear one-class comparison model |

## Inference Flow

```text
S3 curated/
  -> load models/latest.json
  -> download current model artifact
  -> score new curated windows
  -> write anomaly evidence to anomalies/
  -> compare incoming features against baseline.json
  -> write drift evidence to drift/
  -> publish custom CloudWatch metrics
```

The inference script uses state tracking so that normal scheduled runs score only newly created curated feature windows instead of rescoring the entire historical dataset every time.

## Drift Detection

Drift detection is separated from anomaly detection.

Anomaly detection answers:

```text
Is this individual one-minute window unusual?
```

Drift detection answers:

```text
Is the recent data distribution shifting away from the training baseline?
```

The training script computes baseline statistics from the rolling training window and stores them in:

```text
models/baseline.json
```

The inference script compares incoming feature values against this baseline using simple z-score style checks. Drift-monitored features include:

| Feature | Reason |
|---|---|
| `request_count` | Detects traffic volume shifts |
| `avg_latency_ms` | Detects performance degradation |
| `error_rate_5xx` | Detects service reliability shifts |

## Scheduling

The ML server uses cron for scheduled MLOps tasks.

| Job | Schedule | Purpose |
|---|---|---|
| Inference | Every 2 minutes | Score new curated windows |
| Training | Daily | Retrain production Isolation Forest on rolling 7-day data |
| Plot generation | Every 10 minutes | Refresh report/demo plots |
| Producer | Manual or low-cost demo cron | Generate controlled test logs |

## Monitoring and Alarms

CloudWatch is used for operational monitoring.

The CloudWatch dashboard tracks:

| Area | Metrics |
|---|---|
| Kinesis | incoming records, incoming bytes, put success/failure, iterator age |
| Lambda | invocations, errors, duration, throttles |
| EC2 | CPU utilization and instance status |
| Training | training success/failure, training rows, duration |
| Inference | inference success, files scored, duration |
| ML outputs | anomalies detected and drift events detected |

The current alert thresholds are:

| Alarm | Threshold |
|---|---|
| High anomaly count | 250 anomalies per inference period |
| High drift count | 400 drift events per inference period |
| No inference activity | No successful inference for several periods |
| Training failure | Any failed training run |
| Lambda errors | Any Lambda error |
| Kinesis throttling | Any write throttling |
| EC2 status failure | Any failed instance status check |

## Dashboarding

The project uses two dashboard types:

| Dashboard | Purpose |
|---|---|
| CloudWatch Dashboard | Operational health and infrastructure observability |
| Streamlit ML Dashboard | ML evidence, model comparison, plots, and report/demo visuals |

CloudWatch is used to show whether the pipeline is operational. Streamlit is used to show the machine learning results more clearly for the report and presentation.

## Testing Strategy

The recommended final testing strategy has three levels:

### 1. Controlled Synthetic Weekly Test

This is the primary evaluation test. It generates seven days of time-shifted synthetic logs with known scenarios such as normal traffic, traffic spike, latency spike, and error burst. This supports the rolling seven-day retraining story.

### 2. Low-Cost Live Demo Traffic

This keeps a small amount of normal traffic flowing through the system until the presentation. A safe rate is 10 logs per minute, which is enough to keep Kinesis, Lambda, S3, and CloudWatch active without creating unnecessary cost.

### 3. Public Dataset Replay

This is optional and can be used as extra evidence. Public log data can be replayed through the producer, but schema mismatch may require default values for fields such as latency, service name, or IP address.

## Realistic Cost View

The realistic operating mode uses the `t3.large` ML server as the primary always-on machine. The `t3.small` producer does not need to run all the time unless live demo traffic is required.

Approximate monthly cost in `us-east-1`:

| Resource | Estimated Cost |
|---|---:|
| EC2 `t3.large` ML server | about $61/month if 24/7 |
| EC2 `t3.small` producer | $0 if stopped, about $15/month if 24/7 |
| Kinesis 1 provisioned shard | about $11/month |
| S3 | usually less than $1/month for this project size |
| CloudWatch dashboard, alarms, and custom metrics | about $4-$8/month |
| Lambda | usually less than $1/month |

Realistic always-on setup with only the `t3.large` ML server running is approximately:

```text
$78-$83 per month
```

Costs are much lower if the EC2 instances are stopped when not needed.

## Final One-Line Summary

The final system is a hybrid MLOps pipeline where EC2 produces logs, Kinesis and Lambda perform event-driven ingestion and one-minute feature engineering, S3 stores raw data, features, models, anomalies, drift events, and plots, while an EC2 ML server performs scheduled rolling retraining, inference, drift detection, visualization, and dashboarding.
