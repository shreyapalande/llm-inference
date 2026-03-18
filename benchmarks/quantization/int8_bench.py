"""
INT8 benchmark.
  - HF backend   → bitsandbytes load_in_8bit=True
  - ONNX backend → dynamic INT8 quantization via OnnxQuantizer
  - vLLM backend → NOT supported (raises ValueError)
"""
from __future__ import annotations
from benchmarks.metrics import BenchmarkConfig, BenchmarkResult


def run(
    backend: str = "hf",
    model_id: str = "mistralai/Mistral-7B-Instruct-v0.2",
    **kwargs,
) -> BenchmarkResult:
    cfg = BenchmarkConfig(
        model_id=model_id,
        backend=backend,
        quantization="int8",
        **kwargs,
    )

    if backend == "hf":
        from benchmarks.hf_baseline import run_benchmark
        return run_benchmark(cfg)
    elif backend == "onnx":
        from benchmarks.onnx_bench import run_benchmark
        return run_benchmark(cfg)
    elif backend == "vllm":
        raise ValueError("vLLM does not support INT8 via bitsandbytes. Use fp16 or awq.")
    else:
        raise ValueError(f"Unknown backend: {backend!r}")
