"""FP16 benchmarks across all supported backends."""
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
        quantization="fp16",
        **kwargs,
    )

    if backend == "hf":
        from benchmarks.hf_baseline import run_benchmark
        return run_benchmark(cfg)
    elif backend == "vllm":
        from benchmarks.vllm_bench import run_benchmark
        return run_benchmark(cfg)
    elif backend == "onnx":
        from benchmarks.onnx_bench import run_benchmark
        return run_benchmark(cfg)
    else:
        raise ValueError(f"Unknown backend: {backend!r}")
