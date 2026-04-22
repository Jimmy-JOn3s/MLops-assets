#!/usr/bin/env python3
import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import boto3
import pandas as pd
import streamlit as st


BUCKET_NAME = os.environ.get("BUCKET_NAME", "st126118-mlops-project-bucket")
AWS_REGION = os.environ.get("AWS_REGION", "us-east-1")
MODELS_PREFIX = os.environ.get("MODELS_PREFIX", "models/")
ANOMALIES_PREFIX = os.environ.get("ANOMALIES_PREFIX", "anomalies/")
PLOTS_PREFIX = os.environ.get("PLOTS_PREFIX", "plots/")
STATUS_PREFIX = os.environ.get("STATUS_PREFIX", "status/")
EXPERIMENTS_PREFIX = os.environ.get("EXPERIMENTS_PREFIX", "experiments/")

s3 = boto3.client("s3", region_name=AWS_REGION)


st.set_page_config(
    page_title="MLOps Log Anomaly Dashboard",
    page_icon="",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }
    .hero {
        padding: 1.2rem 1.4rem;
        border: 1px solid #334155;
        border-radius: 8px;
        background: #111827;
        margin-bottom: 1rem;
    }
    .hero h1 {
        margin: 0 0 0.35rem 0;
        font-size: 2rem;
    }
    .hero p {
        margin: 0;
        color: #cbd5e1;
        font-size: 1rem;
    }
    div[data-testid="stMetric"] {
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 0.7rem 0.8rem;
        background: #111827;
        color: #f8fafc;
    }
    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] [data-testid="stMetricLabel"],
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #f8fafc !important;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid #334155;
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def read_json(key: str) -> Optional[Dict[str, Any]]:
    try:
        obj = s3.get_object(Bucket=BUCKET_NAME, Key=key)
        return json.loads(obj["Body"].read().decode("utf-8"))
    except Exception:
        return None


def read_bytes(key: str) -> Optional[bytes]:
    try:
        obj = s3.get_object(Bucket=BUCKET_NAME, Key=key)
        return obj["Body"].read()
    except Exception:
        return None


def list_keys(prefix: str) -> List[str]:
    paginator = s3.get_paginator("list_objects_v2")
    keys: List[str] = []
    for page in paginator.paginate(Bucket=BUCKET_NAME, Prefix=prefix):
        for obj in page.get("Contents", []):
            keys.append(obj["Key"])
    return keys


def metric_value(payload: Optional[Dict[str, Any]], field: str, default: Any = "NA") -> Any:
    if not payload:
        return default
    return payload.get(field, default)


def experiment_summary(name: str) -> Optional[Dict[str, Any]]:
    return read_json(f"{EXPERIMENTS_PREFIX}{name}/summary.json")


def experiment_model_comparison() -> Optional[Dict[str, Any]]:
    return read_json(f"{EXPERIMENTS_PREFIX}model_comparison_by_dataset.json")


def synthetic_label_metrics() -> Optional[Dict[str, Any]]:
    return read_json(f"{EXPERIMENTS_PREFIX}synthetic/label_metrics.json")


def experiment_metrics(payload: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not payload:
        return {
            "input_records": 0,
            "windows_scored": 0,
            "anomalies": 0,
            "drift_events": 0,
            "anomaly_rate": 0.0,
            "drift_rate": 0.0,
            "model_type": "NA",
            "mode": "NA",
        }
    key_metrics = payload.get("key_metrics", {})
    input_records = int(payload.get("input_records", 0) or 0)
    windows_scored = int(key_metrics.get("files_scored", 0) or 0)
    anomalies = int(key_metrics.get("anomalies", 0) or 0)
    drift_events = int(key_metrics.get("drift_events", 0) or 0)
    denominator = windows_scored or input_records or 1
    return {
        "input_records": input_records,
        "windows_scored": windows_scored,
        "anomalies": anomalies,
        "drift_events": drift_events,
        "anomaly_rate": anomalies / denominator,
        "drift_rate": drift_events / denominator,
        "model_type": key_metrics.get("model_type", "NA"),
        "mode": payload.get("mode", "NA"),
    }


def show_json(label: str, payload: Optional[Dict[str, Any]]) -> None:
    with st.expander(label, expanded=False):
        st.json(payload or {"status": "not_found"})


def main() -> None:
    st.markdown(
        """
        <div class="hero">
          <h1>Real-Time Log Anomaly Detection ML Dashboard</h1>
          <p>Model registry, comparison results, anomaly evidence, drift evidence, and report-ready plots from S3.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    latest_model = read_json(f"{MODELS_PREFIX}latest.json")
    comparison = read_json(f"{MODELS_PREFIX}model_comparison.json")
    baseline = read_json(f"{MODELS_PREFIX}baseline.json")
    inference_summary = read_json(f"{ANOMALIES_PREFIX}latest_inference_summary.json")
    training_status = read_json(f"{STATUS_PREFIX}training_latest.json")
    inference_status = read_json(f"{STATUS_PREFIX}inference_latest.json")
    plot_summary = read_json(f"{PLOTS_PREFIX}plot_summary.json")

    st.subheader("Current Pipeline Status")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Training Status", metric_value(training_status, "status"))
    c2.metric("Inference Status", metric_value(inference_status, "status"))
    c3.metric("Files Scored", metric_value(inference_summary, "files_scored", 0))
    c4.metric("Current Model", metric_value(latest_model, "model_type"))

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Training Rows", metric_value(latest_model, "num_training_rows", 0))
    c6.metric("Anomalies", metric_value(inference_summary, "anomalies", 0))
    c7.metric("Drift Events", metric_value(inference_summary, "drift_events", 0))
    c8.metric("Lookback Days", metric_value(latest_model, "trained_on_days", 0))

    overview_tab, models_tab, experiments_tab, plots_tab, evidence_tab = st.tabs([
        "Overview",
        "Model Training Results",
        "Experiment Comparison",
        "ML Plots",
        "S3 Evidence",
    ])

    with overview_tab:
        st.subheader("Model Registry")
        left, right = st.columns([1, 1])
        with left:
            st.write("Current production model")
            st.json(latest_model or {"status": "latest.json not found"})
        with right:
            st.write("Drift baseline")
            st.json(baseline or {"status": "baseline.json not found"})

        st.subheader("Finding Summary")
        st.write(
            "Isolation Forest is the production model. LOF and SGD One-Class SVM are trained as comparison baselines. "
            "The dashboard separates anomaly detection from drift monitoring so that individual abnormal windows and "
            "broader distribution shifts can be explained independently."
        )

    with models_tab:
        st.subheader("All Trained Models")
        if comparison and comparison.get("models"):
            rows = []
            for name, values in comparison["models"].items():
                rows.append({
                    "model": name,
                    "rows_scored": values.get("rows_scored"),
                    "anomaly_count": values.get("anomaly_count"),
                    "anomaly_rate": values.get("anomaly_rate"),
                    "score_min": values.get("score_min"),
                    "score_mean": values.get("score_mean"),
                    "score_max": values.get("score_max"),
                    "model_key": values.get("model_key", ""),
                })
            st.dataframe(rows, use_container_width=True)

            model_names = list(comparison["models"].keys())
            model_tabs = st.tabs(model_names)
            for tab, model_name in zip(model_tabs, model_names):
                values = comparison["models"][model_name]
                with tab:
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Rows Scored", values.get("rows_scored", 0))
                    m2.metric("Anomalies", values.get("anomaly_count", 0))
                    m3.metric("Anomaly Rate", f"{float(values.get('anomaly_rate', 0.0)):.3%}")
                    m4.metric("Mean Score", f"{float(values.get('score_mean', 0.0)):.4f}")
                    st.write("Model artifact")
                    st.code(values.get("model_key", "not saved"))
                    st.json(values)
        else:
            st.warning("models/model_comparison.json not found. Run training with --train-all-models.")

    with experiments_tab:
        st.subheader("Controlled Synthetic vs NASA Real-World Replay")
        synthetic = experiment_summary("synthetic")
        nasa = experiment_summary("nasa")
        synthetic_metrics = experiment_metrics(synthetic)
        nasa_metrics = experiment_metrics(nasa)

        left, right = st.columns(2)
        with left:
            st.markdown("### Synthetic Controlled")
            s1, s2, s3 = st.columns(3)
            s1.metric("Input Records", synthetic_metrics["input_records"])
            s2.metric("Windows Scored", synthetic_metrics["windows_scored"])
            s3.metric("Anomalies", synthetic_metrics["anomalies"])
            s4, s5, s6 = st.columns(3)
            s4.metric("Drift Events", synthetic_metrics["drift_events"])
            s5.metric("Anomaly Rate", f"{synthetic_metrics['anomaly_rate']:.2%}")
            s6.metric("Mode", synthetic_metrics["mode"])

        with right:
            st.markdown("### NASA Replay")
            n1, n2, n3 = st.columns(3)
            n1.metric("Input Records", nasa_metrics["input_records"])
            n2.metric("Windows Scored", nasa_metrics["windows_scored"])
            n3.metric("Anomalies", nasa_metrics["anomalies"])
            n4, n5, n6 = st.columns(3)
            n4.metric("Drift Events", nasa_metrics["drift_events"])
            n5.metric("Anomaly Rate", f"{nasa_metrics['anomaly_rate']:.2%}")
            n6.metric("Mode", nasa_metrics["mode"])

        rows = [
            {
                "dataset": "Synthetic controlled",
                "records": synthetic_metrics["input_records"],
                "windows_scored": synthetic_metrics["windows_scored"],
                "anomalies": synthetic_metrics["anomalies"],
                "drift_events": synthetic_metrics["drift_events"],
                "anomaly_rate": synthetic_metrics["anomaly_rate"],
                "drift_rate": synthetic_metrics["drift_rate"],
                "purpose": "Known injected traffic, latency, and error scenarios",
            },
            {
                "dataset": "NASA HTTP replay",
                "records": nasa_metrics["input_records"],
                "windows_scored": nasa_metrics["windows_scored"],
                "anomalies": nasa_metrics["anomalies"],
                "drift_events": nasa_metrics["drift_events"],
                "anomaly_rate": nasa_metrics["anomaly_rate"],
                "drift_rate": nasa_metrics["drift_rate"],
                "purpose": "Uncontrolled real-world HTTP access-log distribution",
            },
        ]
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True)

        chart_df = df.set_index("dataset")[["anomalies", "drift_events"]]
        st.bar_chart(chart_df)

        rate_df = df.set_index("dataset")[["anomaly_rate", "drift_rate"]]
        st.bar_chart(rate_df)

        comparison_by_dataset = experiment_model_comparison()
        if comparison_by_dataset and comparison_by_dataset.get("datasets"):
            st.subheader("Isolation Forest vs LOF by Dataset")
            model_rows = []
            for dataset_name, dataset_payload in comparison_by_dataset["datasets"].items():
                for model_name, values in dataset_payload.get("models", {}).items():
                    model_rows.append({
                        "dataset": dataset_payload.get("label", dataset_name),
                        "model": model_name,
                        "raw_records": dataset_payload.get("raw_records", 0),
                        "feature_windows": dataset_payload.get("feature_windows", 0),
                        "anomaly_count": values.get("anomaly_count", 0),
                        "anomaly_rate": values.get("anomaly_rate", 0.0),
                        "score_mean": values.get("score_mean", 0.0),
                    })
            model_df = pd.DataFrame(model_rows)
            st.dataframe(model_df, use_container_width=True)
            if not model_df.empty:
                count_chart = model_df.pivot(index="dataset", columns="model", values="anomaly_count")
                rate_chart = model_df.pivot(index="dataset", columns="model", values="anomaly_rate")
                c_left, c_right = st.columns(2)
                with c_left:
                    st.caption("Anomaly count by model and dataset")
                    st.bar_chart(count_chart)
                with c_right:
                    st.caption("Anomaly rate by model and dataset")
                    st.bar_chart(rate_chart)
        else:
            st.info("Run evaluate_experiment_models.py to populate Isolation Forest vs LOF results by dataset.")

        label_metrics = synthetic_label_metrics()
        if label_metrics and label_metrics.get("models"):
            st.subheader("Synthetic Scenario-Label Evaluation")
            st.caption(
                "Scenario-derived labels: traffic spike, latency spike, and error burst days are treated as positive anomaly windows."
            )
            label_rows = []
            for model_name, values in label_metrics["models"].items():
                label_rows.append({
                    "model": model_name,
                    "precision": values.get("precision", 0.0),
                    "recall": values.get("recall", 0.0),
                    "f1_score": values.get("f1_score", 0.0),
                    "accuracy": values.get("accuracy", 0.0),
                    "tp": values.get("true_positive", 0),
                    "fp": values.get("false_positive", 0),
                    "tn": values.get("true_negative", 0),
                    "fn": values.get("false_negative", 0),
                    "predicted_anomalies": values.get("predicted_anomalies", 0),
                })
            label_df = pd.DataFrame(label_rows)
            st.dataframe(label_df, use_container_width=True)
            if not label_df.empty:
                st.bar_chart(label_df.set_index("model")[["precision", "recall", "f1_score"]])
            show_json("Synthetic label metrics JSON", label_metrics)
        else:
            st.info("Run evaluate_synthetic_labels.py to populate precision, recall, and F1 for synthetic labels.")

        st.write(
            "Interpretation: the synthetic experiment validates expected behaviour under known injected scenarios. "
            "The NASA replay experiment tests whether the same pipeline can handle a real-world HTTP traffic distribution. "
            "Different anomaly or drift rates are expected and are useful evidence of domain shift."
        )

        show_json("Synthetic experiment summary", synthetic)
        show_json("NASA experiment summary", nasa)

    with plots_tab:
        st.subheader("Report-Ready ML Plots")

        plot_groups = (plot_summary or {}).get("plot_groups", {})
        comparison_plots = (plot_summary or {}).get("comparison_plots", [])

        if plot_groups:
            weekly_tab, monthly_tab, comparison_tab = st.tabs(["Weekly", "Monthly", "Model Comparison"])
            for tab, group_name in [(weekly_tab, "weekly"), (monthly_tab, "monthly")]:
                group = plot_groups.get(group_name, {})
                with tab:
                    st.caption(
                        f"Lookback: {group.get('lookback_days', 'NA')} days | "
                        f"Curated rows: {group.get('curated_rows', 0)} | "
                        f"Anomalies: {group.get('anomaly_records', 0)} | "
                        f"Drift events: {group.get('drift_records', 0)}"
                    )
                    for key in group.get("plots", []):
                        image = read_bytes(key)
                        if image:
                            st.image(image, caption=f"s3://{BUCKET_NAME}/{key}", use_container_width=True)

            with comparison_tab:
                for key in comparison_plots:
                    image = read_bytes(key)
                    if image:
                        st.image(image, caption=f"s3://{BUCKET_NAME}/{key}", use_container_width=True)
        else:
            plot_keys = (plot_summary or {}).get("plots") or [
                key for key in list_keys(PLOTS_PREFIX) if key.endswith(".png")
            ]
            if not plot_keys:
                st.warning("No plots found. Run python3 ec2/training/generate_ml_plots.py from the repo root.")
            for key in plot_keys:
                image = read_bytes(key)
                if image:
                    st.image(image, caption=f"s3://{BUCKET_NAME}/{key}", use_container_width=True)

    with evidence_tab:
        st.subheader("Latest S3 Outputs")
        show_json("Training status JSON", training_status)
        show_json("Inference status JSON", inference_status)
        show_json("Inference summary JSON", inference_summary)
        show_json("Plot summary JSON", plot_summary)

    st.caption(f"Dashboard refreshed by browser reload. Generated at {datetime.now(timezone.utc).isoformat()}")


if __name__ == "__main__":
    main()
