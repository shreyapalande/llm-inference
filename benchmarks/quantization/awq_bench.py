"""
AWQ (Activation-aware Weight Quantization) benchmark.

Supported backends:
  - hf    → AutoAWQForCausalLM (autoawq package required)
  - vllm  → native AWQ support via --quantization awq

For HF backend the model_id should point to a pre-quantized AWQ checkpoint,
e.g. "TheBloke/Mistral-7B-Instruct-v0.2-AWQ".

For vLLM the engine is configured with quantization="awq" automatically.
"""
from __future__ import annotations
from benchmarks.metrics import BenchmarkConfig, BenchmarkResult

# Default AWQ checkpoint (publicly available pre-quantized)
_AWQ_MODEL_ID = "TheBloke/Mistral-7B-Instruct-v0.2-AWQ"


def run(
    backend: str = "hf",
    model_id: str = _AWQ_MODEL_ID,
    **kwargs,
) -> BenchmarkResult:
    cfg = BenchmarkConfig(
        model_id=model_id,
        backend=backend,
        quantization="awq",
        **kwargs,
    )

    if backend == "hf":
        from benchmarks.hf_baseline import run_benchmark
        return run_benchmark(cfg)
    elif backend == "vllm":
        from benchmarks.vllm_bench import run_benchmark
        return run_benchmark(cfg)
    elif backend == "onnx":
        raise ValueError("AWQ is not supported with the ONNX backend.")
    else:
        raise ValueError(f"Unknown backend: {backend!r}")
