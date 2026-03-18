"""
vllm_bench.py
─────────────
vLLM inference benchmark for Mistral-7B-Instruct-v0.2.

vLLM manages its own KV-cache and uses a PagedAttention kernel; it supports
FP16 natively and AWQ quantization via --quantization awq.  BitsAndBytes
int8/int4 are NOT supported by vLLM — those variants are skipped here.

Requires: Linux + CUDA (not available on Windows CPU dev machine).
On import failures the module degrades gracefully so the rest of the project
still loads on CPU-only machines.
"""

from __future__ import annotations

import logging
import time
from typing import Iterator

from benchmarks.metrics import (
    BenchmarkConfig,
    BenchmarkResult,
    aggregate_runs,
    reset_peak_memory,
    get_peak_memory_mib,
)

logger = logging.getLogger(__name__)

_VLLM_AVAILABLE = False
try:
    from vllm import LLM, SamplingParams  # type: ignore
    _VLLM_AVAILABLE = True
except ImportError:
    logger.warning("vLLM not installed. vllm_bench will be unavailable.")


# ── vLLM engine loader ────────────────────────────────────────────────────────

def _build_engine(config: BenchmarkConfig) -> "LLM":
    """Construct a vLLM LLM engine respecting the quantization setting."""
    quant = config.quantization.lower()

    if quant in ("int8", "int4_nf4"):
        raise ValueError(
            f"vLLM does not support bitsandbytes quantization ({quant}). "
            "Use backend='hf' for int8/int4_nf4."
        )

    vllm_quant = "awq" if quant == "awq" else None

    engine = LLM(
        model=config.model_id,
        dtype="float16",
        quantization=vllm_quant,
        max_model_len=2048,
        gpu_memory_utilization=0.90,
        trust_remote_code=False,
    )
    return engine


# ── Streaming via AsyncEngine (accurate TTFT) ─────────────────────────────────

def _stream_with_async_engine(config: BenchmarkConfig) -> tuple[list[float], list[float], float, int]:
    """
    Use vllm.AsyncLLMEngine for token-level streaming to get accurate TTFT.
    Returns (ttft_runs, throughput_runs, peak_mem_mib, total_tokens).
    """
    import asyncio
    try:
        from vllm import AsyncLLMEngine, AsyncEngineArgs  # type: ignore
        from vllm.sampling_params import SamplingParams  # type: ignore
    except ImportError:
        raise RuntimeError("vLLM AsyncLLMEngine not available.")

    quant = config.quantization.lower()
    vllm_quant = "awq" if quant == "awq" else None

    engine_args = AsyncEngineArgs(
        model=config.model_id,
        dtype="float16",
        quantization=vllm_quant,
        max_model_len=2048,
        gpu_memory_utilization=0.90,
    )
    engine = AsyncLLMEngine.from_engine_args(engine_args)

    sampling_params = SamplingParams(
        max_tokens=config.max_new_tokens,
        temperature=0.0,
    )

    # Format prompt
    from transformers import AutoTokenizer  # type: ignore
    tokenizer = AutoTokenizer.from_pretrained(config.model_id)
    messages = [{"role": "user", "content": config.prompt}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_tokens = tokenizer(prompt, return_tensors="pt")["input_ids"].shape[-1]

    async def _run_one(request_id: str) -> tuple[float, float, int]:
        """Returns (ttft_s, throughput_tok_s, n_tokens)."""
        import torch
        torch.cuda.synchronize()
        start = time.perf_counter()
        first_token_time = None
        n_tokens = 0

        async for output in engine.generate(prompt, sampling_params, request_id=request_id):
            if first_token_time is None and output.outputs:
                torch.cuda.synchronize()
                first_token_time = time.perf_counter() - start
            n_tokens = sum(len(o.token_ids) for o in output.outputs)

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        ttft = first_token_time or elapsed
        throughput = n_tokens / max(elapsed, 1e-9)
        return ttft, throughput, n_tokens

    async def _run_all() -> tuple[list[float], list[float], int]:
        ttft_runs, throughput_runs = [], []
        total = 0
        total_runs = config.warm_up_runs + config.num_runs
        for i in range(total_runs):
            reset_peak_memory()
            ttft, tput, n = await _run_one(request_id=f"req-{i}")
            if i >= config.warm_up_runs:
                ttft_runs.append(ttft)
                throughput_runs.append(tput)
                total = n
        return ttft_runs, throughput_runs, total

    ttft_runs, throughput_runs, total_tokens = asyncio.run(_run_all())
    peak_mem = get_peak_memory_mib()

    return ttft_runs, throughput_runs, peak_mem, total_tokens, prompt_tokens


# ── Sync fallback (no per-token streaming, approx TTFT) ─────────────────────

def _benchmark_sync(config: BenchmarkConfig) -> BenchmarkResult:
    """
    Use the synchronous LLM interface.  TTFT is approximated as
    total_time / n_tokens (conservative lower bound).
    """
    engine = _build_engine(config)
    sampling_params = SamplingParams(
        max_tokens=config.max_new_tokens,
        temperature=0.0,
    )

    from transformers import AutoTokenizer  # type: ignore
    tokenizer = AutoTokenizer.from_pretrained(config.model_id)
    messages = [{"role": "user", "content": config.prompt}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_tokens = tokenizer(prompt, return_tensors="pt")["input_ids"].shape[-1]

    ttft_runs, throughput_runs = [], []
    total_tokens = 0

    import torch
    total_runs = config.warm_up_runs + config.num_runs
    for i in range(total_runs):
        reset_peak_memory()
        torch.cuda.synchronize()
        start = time.perf_counter()
        outputs = engine.generate([prompt], sampling_params)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        n_tokens = len(outputs[0].outputs[0].token_ids)
        total_tokens = n_tokens

        if i < config.warm_up_runs:
            continue

        ttft_runs.append(elapsed / max(n_tokens, 1))
        throughput_runs.append(n_tokens / max(elapsed, 1e-9))

    peak_mem = get_peak_memory_mib()
    return aggregate_runs(
        ttft_runs=ttft_runs,
        throughput_runs=throughput_runs,
        peak_memory_mib=peak_mem,
        config=config,
        total_output_tokens=total_tokens,
        prompt_tokens=prompt_tokens,
    )


# ── Public entry point ────────────────────────────────────────────────────────

def run_benchmark(config: BenchmarkConfig | None = None) -> BenchmarkResult:
    """
    Run vLLM benchmark.  Prefers AsyncLLMEngine for accurate TTFT; falls back
    to sync LLM if async engine is unavailable.
    """
    if not _VLLM_AVAILABLE:
        raise RuntimeError(
            "vLLM is not installed. Install it on a Linux+CUDA machine: "
            "pip install vllm"
        )

    if config is None:
        config = BenchmarkConfig(backend="vllm", quantization="fp16")

    config.backend = "vllm"
    logger.info("vLLM benchmark | quant=%s device=%s", config.quantization, config.device)

    try:
        ttft_runs, throughput_runs, peak_mem, total_tokens, prompt_tokens = (
            _stream_with_async_engine(config)
        )
        return aggregate_runs(
            ttft_runs=ttft_runs,
            throughput_runs=throughput_runs,
            peak_memory_mib=peak_mem,
            config=config,
            total_output_tokens=total_tokens,
            prompt_tokens=prompt_tokens,
        )
    except Exception as exc:
        logger.warning("AsyncLLMEngine failed (%s); falling back to sync.", exc)
        return _benchmark_sync(config)


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json, sys

    logging.basicConfig(level=logging.INFO)
    quant = sys.argv[1] if len(sys.argv) > 1 else "fp16"
    cfg = BenchmarkConfig(backend="vllm", quantization=quant)
    result = run_benchmark(cfg)
    print(json.dumps(result.to_dict(), indent=2))
