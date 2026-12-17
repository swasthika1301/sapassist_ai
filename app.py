"""Professional Streamlit dashboard for SAPAssist AI."""

from __future__ import annotations

import json
import os
from pathlib import Path

import requests
import streamlit as st

st.set_page_config(page_title="SAPAssist AI", page_icon="SAP", layout="wide")
st.title("SAPAssist AI")
st.caption("Enterprise SAP support ticket analysis")

api_url = os.getenv("SAPASSIST_API_URL", "http://127.0.0.1:8000")

if "history" not in st.session_state:
    st.session_state.history = []

ticket = st.text_area(
    "SAP support ticket",
    height=180,
    placeholder="Example: Unable to create a purchase order in SAP.",
)
col1, col2 = st.columns([1, 1])
with col1:
    analyze = st.button("Analyze ticket", type="primary", use_container_width=True)
with col2:
    clear = st.button("Clear", use_container_width=True)

if clear:
    st.session_state.history = []
    st.rerun()

if analyze:
    if not ticket or len(ticket.strip()) < 3:
        st.error("Enter at least 3 characters describing the SAP issue.")
    else:
        with st.spinner("Analyzing ticket..."):
            try:
                response = requests.post(
                    f"{api_url}/predict",
                    json={"ticket_description": ticket.strip()},
                    timeout=300,
                )
                if response.status_code != 200:
                    st.error(response.json().get("detail", f"API returned HTTP {response.status_code}"))
                else:
                    result = response.json()
                    st.session_state.history.insert(0, {"ticket": ticket.strip(), "result": result})
                    a, b = st.columns([1, 3])
                    with a:
                        st.metric("SAP module", result["sap_module"])
                        st.metric("Priority", result["priority"])
                    with b:
                        st.subheader("Issue summary")
                        st.write(result["issue_summary"])
                        st.subheader("Troubleshooting recommendations")
                        for step in result["troubleshooting_steps"]:
                            st.write(f"- {step}")
                        st.subheader("Recommended next action")
                        st.success(result["recommended_next_action"])
            except requests.RequestException as exc:
                st.error(f"Could not connect to the SAPAssist API: {exc}")

st.divider()
left, right = st.columns(2)

with left:
    st.subheader("Dataset analytics")
    raw_dir = Path("data/raw")
    processed_dir = Path("data/processed")
    source_files = []
    if raw_dir.exists():
        source_files = [p for p in raw_dir.iterdir() if p.suffix.lower() in {".json", ".jsonl", ".csv"}]
    processed_files = []
    if processed_dir.exists():
        processed_files = [p for p in processed_dir.glob("*.jsonl")]
    if not source_files and not processed_files:
        st.info("Dataset statistics will appear when an Adaption export is added.")
    else:
        st.write({"raw_source_files": len(source_files), "processed_splits": len(processed_files)})
        for split in ("train", "validation", "test"):
            path = processed_dir / f"{split}.jsonl"
            if path.exists():
                count = sum(1 for line in path.open("r", encoding="utf-8") if line.strip())
                st.metric(split.title(), count)

with right:
    st.subheader("Model evaluation")
    report = Path("results/evaluation_metrics.json")
    if report.exists():
        metrics = json.loads(report.read_text(encoding="utf-8"))
        st.json(metrics)
    else:
        st.info("No evaluation metrics are available. Run src.evaluate after providing models and test data.")

st.subheader("Prediction history")
if not st.session_state.history:
    st.caption("No predictions in this session.")
else:
    for item in st.session_state.history:
        with st.expander(item["ticket"][:100]):
            st.json(item["result"])
