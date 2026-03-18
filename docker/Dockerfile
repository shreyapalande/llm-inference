# ── Base: CUDA 12.1 + Python 3.11 ────────────────────────────────────────────
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# ── System dependencies ───────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-dev \
    python3-pip \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1 && \
    update-alternatives --install /usr/bin/pip pip /usr/bin/pip3 1

# ── Upgrade pip / setuptools ──────────────────────────────────────────────────
RUN pip install --upgrade pip setuptools wheel

# ── Python dependencies ───────────────────────────────────────────────────────
WORKDIR /app
COPY requirements.txt .

# Install PyTorch with CUDA 12.1 first (must pin before transformers)
RUN pip install torch==2.2.2 torchvision --index-url https://download.pytorch.org/whl/cu121

# Install remaining requirements (vllm uncommented for GPU container)
RUN sed -i 's/# vllm/vllm/' requirements.txt && pip install -r requirements.txt

# ── Copy project source ───────────────────────────────────────────────────────
COPY benchmarks/ benchmarks/
COPY api/        api/
COPY dashboard/  dashboard/
COPY results/    results/

# Ensure results dir exists
RUN mkdir -p results

# ── Expose ports ──────────────────────────────────────────────────────────────
#  8000 → FastAPI
#  8501 → Streamlit
EXPOSE 8000 8501

# ── Default: run the API ──────────────────────────────────────────────────────
# Override CMD in docker-compose to run Streamlit or the benchmark runner.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
