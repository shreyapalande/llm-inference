# LLM Inference Benchmark Dashboard

Systematic benchmarking of **Mistral-7B-Instruct-v0.2** across inference backends
and quantization schemes, with a live Streamlit dashboard.

## Benchmarked matrix

| Backend | FP16 | INT8 | INT4-NF4 | AWQ |
|---------|------|------|----------|-----|
| HuggingFace Transformers | ✅ | ✅ | ✅ | ✅ |
| vLLM | ✅ | ❌ | ❌ | ✅ |
| ONNX Runtime | ✅ | ✅ | ❌ | ❌ |

## Metrics

| Metric | Description |
|--------|-------------|
| **TTFT** | Time-To-First-Token (seconds) – streaming latency |
| **Throughput** | Output tokens / second |
| **Peak GPU Memory** | `torch.cuda.max_memory_allocated()` in MiB |

---

## Project structure

```
llm-inference-benchmark/
├── benchmarks/
│   ├── metrics.py          # Core measurement primitives
│   ├── hf_baseline.py      # HuggingFace backend (all quants)
│   ├── vllm_bench.py       # vLLM backend
│   ├── onnx_bench.py       # ONNX Runtime backend
│   ├── runner.py           # Orchestrator + CLI
│   └── quantization/
│       ├── fp16_bench.py
│       ├── int8_bench.py
│       ├── int4_nf4_bench.py
│       └── awq_bench.py
├── api/
│   ├── main.py             # FastAPI app
│   └── models.py           # Pydantic schemas
├── dashboard/
│   └── app.py              # Streamlit dashboard
├── notebooks/
│   └── kaggle_benchmark.ipynb
├── results/                # JSON outputs (gitignored)
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml
└── requirements.txt
```

---

## Quick start

### Local development (CPU-only Windows)

```bash
pip install -r requirements.txt
# Start the API (no GPU required for API server itself)
python -m api.main
# Start the dashboard
streamlit run dashboard/app.py
```

The dashboard reads from `./results/` by default. Point it at the API
(`http://localhost:8000`) to trigger runs via the sidebar.

### GPU benchmarking on Kaggle

1. Upload or clone this repo to Kaggle.
2. Enable **GPU T4 x2** and **Internet access**.
3. Add your HuggingFace token as a Kaggle Secret named `KAGGLE_HF_TOKEN`.
4. Open `notebooks/kaggle_benchmark.ipynb` and run all cells.
5. Download `results/latest.json` and drop it into `./results/` locally.

### Docker (Linux + CUDA)

```bash
# Build and start API + Dashboard
HF_TOKEN=your_token docker compose -f docker/docker-compose.yml up --build

# Run the full benchmark suite
docker compose -f docker/docker-compose.yml --profile runner run --rm runner \
    --backend hf vllm --quant fp16 int8 awq

# API:       http://localhost:8000
# Dashboard: http://localhost:8501
# API docs:  http://localhost:8000/docs
```

### CLI benchmark runner (GPU machine)

```bash
# All backends / all quants
python -m benchmarks.runner

# Specific combination
python -m benchmarks.runner --backend hf --quant fp16 int8 --num-runs 5

# Single backend via module
python benchmarks/hf_baseline.py fp16
python benchmarks/vllm_bench.py awq
python benchmarks/onnx_bench.py int8
```

---

## API reference

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/benchmark` | Enqueue a benchmark job |
| `GET`  | `/benchmark/{job_id}` | Poll job status / get result |
| `GET`  | `/results` | List all results (filterable) |
| `GET`  | `/results/latest` | Latest result set |
| `DELETE` | `/results` | Clear all results |
| `GET`  | `/health` | Health check |

Interactive docs: `http://localhost:8000/docs`

### Example: trigger a benchmark via curl

```bash
curl -X POST http://localhost:8000/benchmark \
  -H "Content-Type: application/json" \
  -d '{
    "backend": "hf",
    "quantization": "int4_nf4",
    "max_new_tokens": 256,
    "num_runs": 3
  }'
# → {"job_id": "...", "status": "pending"}

curl http://localhost:8000/benchmark/<job_id>
# → {"status": "completed", "result": {...}}
```

---

## Design notes

### TTFT measurement

- **HF backend**: uses `TextIteratorStreamer` in a background thread; wall-clock
  time to first yielded token is recorded with `torch.cuda.synchronize()` barriers.
- **vLLM backend**: `AsyncLLMEngine` yields `RequestOutput` objects; TTFT is the
  time until `output.outputs` is non-empty.
- **ONNX backend**: greedy decoding loop; TTFT is the time after the first
  `session.run()` call completes.

### Quantization notes

| Scheme | Library | Bits | Notes |
|--------|---------|------|-------|
| FP16 | PyTorch native | 16 | Baseline; requires ~14 GB GPU RAM |
| INT8 | bitsandbytes | 8 | ~7 GB; slight quality loss |
| INT4-NF4 | bitsandbytes (QLoRA) | 4 | ~4 GB; double quantization |
| AWQ | autoawq | 4 | ~4 GB; better quality than NF4; uses pre-quantized ckpt |

### vLLM limitations

vLLM does not support bitsandbytes (`load_in_8bit` / `load_in_4bit`).
Use the `hf` backend for INT8/INT4-NF4, or `awq` for 4-bit on vLLM.

---

## Requirements

- **GPU benchmarking**: Linux, CUDA 12.1+, ≥16 GB VRAM (A100/V100/T4 x2)
- **Dashboard / API**: any machine with Python 3.10+

## License

MIT
