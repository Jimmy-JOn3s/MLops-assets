#!/usr/bin/env python3
import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import boto3
import streamlit as st


BUCKET_NAME = os.environ.get("BUCKET_NAME", "st126118-mlops-project-bucket")
AWS_REGION = os.environ.get("AWS_REGION", "us-east-1")
MODELS_PREFIX = os.environ.get("MODELS_PREFIX", "models/")
ANOMALIES_PREFIX = os.environ.get("ANOMALIES_PREFIX", "anomalies/")
PLOTS_PREFIX = os.environ.get("PLOTS_PREFIX", "plots/")
STATUS_PREFIX = os.environ.get("STATUS_PREFIX", "status/")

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

    overview_tab, models_tab, plots_tab, evidence_tab = st.tabs([
        "Overview",
        "Model Training Results",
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
                st.warning("No plots found. Run python3 generate_ml_plots.py.")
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
