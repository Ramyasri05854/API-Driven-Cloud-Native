from pathlib import Path
import json
import pandas as pd
import streamlit as st

st.set_page_config(page_title="AIMLCZG549 DataOps & API Dashboard", layout="wide")
st.title("AIMLCZG549 — Cloud Data Pipeline & Application Monitor")
st.caption("Automated DataOps workflow scheduled every 2 minutes (120s)")

log_path = Path("data/logs/pipeline_runs.jsonl")
prep_report_path = Path("data/processed/preprocessing_report.json")
eda_report_path = Path("data/processed/eda/eda_report.json")

if st.button("Refresh View"):
    st.rerun()

runs = []
if log_path.exists():
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            runs.append(json.loads(line))

if runs:
    df_runs = pd.DataFrame(runs)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Runs", len(df_runs))
    c2.metric("Latest Status", runs[-1]["status"])
    c3.metric("Last Duration (s)", runs[-1]["duration_sec"])
    c4.metric("Rows Processed", runs[-1]["rows_processed"])

    st.subheader("Pipeline Execution Logs (Every 2 Minutes)")
    st.dataframe(df_runs.iloc[::-1], use_container_width=True)
else:
    st.info("No pipeline runs logged yet. Start `src/pipeline_runner.py` to record 2-minute runs.")

st.subheader("EDA Visualizations")
col_a, col_b, col_c = st.columns(3)
for col, img_file, caption in [
    (col_a, Path("data/processed/eda/univariate_mean_radius.png"), "Univariate: Mean Radius"),
    (col_b, Path("data/processed/eda/bivariate_radius_vs_diagnosis.png"), "Bivariate: Radius vs Diagnosis"),
    (col_c, Path("data/processed/eda/correlation_heatmap.png"), "Correlation Heatmap"),
]:
    if img_file.exists():
        col.image(str(img_file), caption=caption, use_container_width=True)

if prep_report_path.exists() and eda_report_path.exists():
    with st.expander("Latest Pre-processing & EDA Summary JSON"):
        st.json({
            "preprocessing_top_feature": next(
                iter(json.loads(eda_report_path.read_text())["top_feature_importances"].items()),
                None,
            ),
            "missing_before_total": json.loads(prep_report_path.read_text())["total_missing_before"],
            "missing_after_total": json.loads(prep_report_path.read_text())["total_missing_after"],
        })