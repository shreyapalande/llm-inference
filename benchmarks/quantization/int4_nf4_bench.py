"""
INT4-NF4 benchmark.
Uses bitsandbytes BitsAndBytesConfig with:
  load_in_4bit=True, bnb_4bit_quant_type="nf4", double_quant=True
Only supported on the HF backend.
"""
from __future__ import annotations
from benchmarks.metrics import BenchmarkConfig, BenchmarkResult


def run(
    backend: str = "hf",
    model_id: str = "mistralai/Mistral-7B-Instruct-v0.2",
    **kwargs,
) -> BenchmarkResult:
    if backend != "hf":
        raise ValueError(
            f"INT4-NF4 is only supported with the 'hf' backend, got: {backend!r}. "
            "Use awq for vLLM 4-bit."
        )

    cfg = BenchmarkConfig(
        model_id=model_id,
        backend="hf",
        quantization="int4_nf4",
        **kwargs,
    )

    from benchmarks.hf_baseline import run_benchmark
    return run_benchmark(cfg)
