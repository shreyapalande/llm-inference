"""
dashboard/app.py
────────────────
Streamlit dashboard for visualizing LLM inference benchmark results.

Launch:
    streamlit run dashboard/app.py

The dashboard can consume results from two sources (selectable in sidebar):
  1. Local JSON files in ./results/
  2. Live FastAPI backend (http://localhost:8000)

Metrics displayed:
  - TTFT (Time-To-First-Token) bar chart
  - Throughput (tokens/sec) bar chart
  - Peak GPU Memory bar chart
  - Scatter: Throughput vs Memory (bubble = TTFT)
  - Raw results table
  - Trigger new benchmark runs via the API
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="LLM Inference Benchmark Dashboard",
    page_icon="⚡",
    layout="wide",
)

st.title("⚡ LLM Inference Benchmark Dashboard")
st.caption("Mistral-7B-Instruct-v0.2 | HF Transformers · vLLM · ONNX Runtime")

# ── Sidebar: data source ──────────────────────────────────────────────────────

st.sidebar.header("Data Source")
source = st.sidebar.radio(
    "Load results from",
    ["Local JSON files", "FastAPI backend"],
)
api_url = st.sidebar.text_input("API base URL", value="http://localhost:8000")

RESULTS_DIR = Path("results")

# Color palette per backend
BACKEND_COLORS = {"hf": "#4C72B0", "vllm": "#DD8452", "onnx": "#55A868"}
QUANT_PATTERNS = {"fp16": "", "int8": "/", "int4_nf4": "x", "awq": "."}


# ── Data loading ──────────────────────────────────────────────────────────────

def _load_local() -> list[dict]:
    rows = []
    if not RESULTS_DIR.exists():
        return rows
    for path in sorted(RESULTS_DIR.glob("*.json")):
        if path.name == "latest.json":
            continue
        try:
            with open(path) as f:
                data = json.load(f)
            items = data.get("results", [data])
            rows.extend(items)
        except Exception:
            pass
    return rows


def _load_api(base_url: str) -> list[dict]:
    try:
        import httpx
        resp = httpx.get(f"{base_url}/results", timeout=5)
        resp.raise_for_status()
        return resp.json().get("results", [])
    except Exception as exc:
        st.sidebar.error(f"API error: {exc}")
        return []


@st.cache_data(ttl=30)
def load_results(source: str, api_url: str) -> pd.DataFrame:
    if source == "Local JSON files":
        rows = _load_local()
    else:
        rows = _load_api(api_url)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["label"] = df["backend"] + " / " + df["quantization"]
    return df


# ── Sidebar: run new benchmark ────────────────────────────────────────────────

st.sidebar.markdown("---")
st.sidebar.header("Run New Benchmark")

with st.sidebar.form("bench_form"):
    run_backend = st.selectbox("Backend", ["hf", "vllm", "onnx"])
    run_quant   = st.selectbox("Quantization", ["fp16", "int8", "int4_nf4", "awq"])
    run_model   = st.text_input("Model ID", value="mistralai/Mistral-7B-Instruct-v0.2")
    run_tokens  = st.slider("Max new tokens", 64, 512, 256, step=64)
    run_runs    = st.slider("Timed runs", 1, 5, 3)
    submitted   = st.form_submit_button("▶ Enqueue Benchmark")

if submitted:
    try:
        import httpx
        payload = {
            "backend": run_backend,
            "quantization": run_quant,
            "model_id": run_model,
            "max_new_tokens": run_tokens,
            "num_runs": run_runs,
        }
        resp = httpx.post(f"{api_url}/benchmark", json=payload, timeout=10)
        resp.raise_for_status()
        job = resp.json()
        st.sidebar.success(f"Job enqueued: `{job['job_id']}`")
        st.sidebar.caption("Refresh the page to see results after completion.")
    except Exception as exc:
        st.sidebar.error(f"Failed to enqueue: {exc}")

# ── Load data ─────────────────────────────────────────────────────────────────

if st.button("🔄 Refresh results"):
    st.cache_data.clear()

df = load_results(source, api_url)

if df.empty:
    st.info(
        "No results found. Run benchmarks from the sidebar or via the API, "
        "then click **Refresh results**."
    )
    st.stop()

# ── Filters ───────────────────────────────────────────────────────────────────

col1, col2 = st.columns(2)
with col1:
    backends = st.multiselect(
        "Backends", sorted(df["backend"].unique()), default=list(df["backend"].unique())
    )
with col2:
    quants = st.multiselect(
        "Quantization", sorted(df["quantization"].unique()),
        default=list(df["quantization"].unique()),
    )

fdf = df[df["backend"].isin(backends) & df["quantization"].isin(quants)].copy()

if fdf.empty:
    st.warning("No data matches the selected filters.")
    st.stop()

# ── KPI cards ─────────────────────────────────────────────────────────────────

st.markdown("---")
k1, k2, k3, k4 = st.columns(4)
best_tput = fdf.loc[fdf["throughput_tok_s"].idxmax()]
best_ttft = fdf.loc[fdf["ttft_s"].idxmin()]
best_mem  = fdf.loc[fdf["peak_memory_mib"].replace(0, float("inf")).idxmin()]

k1.metric("Best Throughput", f"{best_tput['throughput_tok_s']:.1f} tok/s",
          delta=f"{best_tput['label']}")
k2.metric("Best TTFT",       f"{best_ttft['ttft_s']*1000:.0f} ms",
          delta=f"{best_ttft['label']}")
k3.metric("Lowest GPU Mem",
          f"{best_mem['peak_memory_mib']:.0f} MiB" if best_mem["peak_memory_mib"] > 0 else "N/A",
          delta=f"{best_mem['label']}")
k4.metric("Configurations", len(fdf))

# ── Charts ────────────────────────────────────────────────────────────────────

st.markdown("---")
st.subheader("Metric Comparison")

tab1, tab2, tab3, tab4 = st.tabs(
    ["⏱ TTFT", "🚀 Throughput", "🧠 GPU Memory", "🔵 Throughput vs Memory"]
)

with tab1:
    fig = px.bar(
        fdf.sort_values("ttft_s"),
        x="label", y="ttft_s",
        color="backend",
        color_discrete_map=BACKEND_COLORS,
        pattern_shape="quantization",
        labels={"ttft_s": "TTFT (s)", "label": ""},
        title="Time-To-First-Token (lower is better)",
        text_auto=".3f",
    )
    fig.update_layout(xaxis_tickangle=-30)
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    fig = px.bar(
        fdf.sort_values("throughput_tok_s", ascending=False),
        x="label", y="throughput_tok_s",
        color="backend",
        color_discrete_map=BACKEND_COLORS,
        pattern_shape="quantization",
        labels={"throughput_tok_s": "Tokens / second", "label": ""},
        title="Throughput (higher is better)",
        text_auto=".1f",
    )
    fig.update_layout(xaxis_tickangle=-30)
    st.plotly_chart(fig, use_container_width=True)

with tab3:
    mem_df = fdf[fdf["peak_memory_mib"] > 0].copy()
    if mem_df.empty:
        st.info("No GPU memory data available (CPU-only or not measured).")
    else:
        fig = px.bar(
            mem_df.sort_values("peak_memory_mib"),
            x="label", y="peak_memory_mib",
            color="backend",
            color_discrete_map=BACKEND_COLORS,
            pattern_shape="quantization",
            labels={"peak_memory_mib": "Peak GPU Memory (MiB)", "label": ""},
            title="Peak GPU Memory (lower is better)",
            text_auto=".0f",
        )
        fig.update_layout(xaxis_tickangle=-30)
        st.plotly_chart(fig, use_container_width=True)

with tab4:
    mem_df = fdf[fdf["peak_memory_mib"] > 0].copy()
    if mem_df.empty:
        st.info("No GPU memory data available.")
    else:
        fig = px.scatter(
            mem_df,
            x="peak_memory_mib",
            y="throughput_tok_s",
            size="ttft_s",
            color="backend",
            color_discrete_map=BACKEND_COLORS,
            symbol="quantization",
            hover_name="label",
            hover_data={"ttft_s": ":.3f", "peak_memory_mib": ":.0f",
                        "throughput_tok_s": ":.1f"},
            labels={
                "peak_memory_mib": "Peak GPU Memory (MiB)",
                "throughput_tok_s": "Throughput (tok/s)",
                "ttft_s": "TTFT (s)",
            },
            title="Throughput vs GPU Memory  (bubble size = TTFT; smaller TTFT = smaller bubble)",
        )
        fig.update_traces(marker=dict(opacity=0.85, line=dict(width=1, color="white")))
        st.plotly_chart(fig, use_container_width=True)

# ── Per-run variance ──────────────────────────────────────────────────────────

st.markdown("---")
st.subheader("Run-level Variance (TTFT)")

variance_data = []
for _, row in fdf.iterrows():
    runs = row.get("ttft_runs") or []
    for i, val in enumerate(runs):
        variance_data.append({"label": row["label"], "run": i + 1, "ttft_s": val})

if variance_data:
    vdf = pd.DataFrame(variance_data)
    fig = px.box(
        vdf, x="label", y="ttft_s",
        color="label",
        points="all",
        labels={"ttft_s": "TTFT (s)", "label": ""},
        title="TTFT distribution per configuration",
    )
    fig.update_layout(showlegend=False, xaxis_tickangle=-30)
    st.plotly_chart(fig, use_container_width=True)

# ── Raw data table ────────────────────────────────────────────────────────────

st.markdown("---")
st.subheader("Raw Results")

display_cols = [
    "backend", "quantization", "ttft_s", "throughput_tok_s",
    "peak_memory_mib", "total_output_tokens", "prompt_tokens",
    "num_runs", "model_id",
]
display_cols = [c for c in display_cols if c in fdf.columns]

st.dataframe(
    fdf[display_cols].style.format({
        "ttft_s": "{:.4f}",
        "throughput_tok_s": "{:.2f}",
        "peak_memory_mib": "{:.1f}",
    }),
    use_container_width=True,
)

# Download button
csv = fdf[display_cols].to_csv(index=False)
st.download_button(
    "⬇ Download CSV",
    data=csv,
    file_name="benchmark_results.csv",
    mime="text/csv",
)
