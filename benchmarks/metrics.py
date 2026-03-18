"""
metrics.py
──────────
Primitives for measuring LLM inference performance.

Three core metrics
  - TTFT   : Time-To-First-Token (seconds) — latency perceived by user
  - Throughput: tokens / second (output tokens only)
  - Peak GPU memory (MiB) — torch.cuda.max_memory_allocated

All measurement helpers are backend-agnostic; each benchmark module calls
them via the provided context managers / helper functions.
"""

from __future__ import annotations

import time
import dataclasses
from contextlib import contextmanager
from typing import Optional

try:
    import torch
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False


# ── Data models ───────────────────────────────────────────────────────────────

@dataclasses.dataclass
class BenchmarkConfig:
    model_id: str = "mistralai/Mistral-7B-Instruct-v0.2"
    backend: str = "hf"                 # hf | vllm | onnx
    quantization: str = "fp16"          # fp16 | int8 | int4_nf4 | awq
    prompt: str = "Explain the theory of relativity in simple terms."
    max_new_tokens: int = 256
    num_runs: int = 3                   # warm-up excluded; median reported
    warm_up_runs: int = 1
    device: str = "cuda"                # cuda | cpu
    batch_size: int = 1


@dataclasses.dataclass
class BenchmarkResult:
    backend: str
    quantization: str
    ttft_s: float                       # seconds
    throughput_tok_s: float             # tokens / second
    peak_memory_mib: float              # MiB; 0.0 on CPU
    total_output_tokens: int
    num_runs: int
    model_id: str
    prompt_tokens: int = 0
    # raw per-run values (for variance / box-plots)
    ttft_runs: list[float] = dataclasses.field(default_factory=list)
    throughput_runs: list[float] = dataclasses.field(default_factory=list)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


# ── GPU memory helpers ────────────────────────────────────────────────────────

def reset_peak_memory() -> None:
    """Reset PyTorch CUDA peak memory counter."""
    if _TORCH_AVAILABLE and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def get_peak_memory_mib() -> float:
    """Return peak CUDA memory allocated since last reset, in MiB."""
    if _TORCH_AVAILABLE and torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 ** 2)
    return 0.0


# ── Timing context managers ───────────────────────────────────────────────────

class _Timer:
    """Simple wall-clock timer."""
    def __init__(self):
        self.start: float = 0.0
        self.elapsed: float = 0.0

    def __enter__(self):
        if _TORCH_AVAILABLE and torch.cuda.is_available():
            torch.cuda.synchronize()
        self.start = time.perf_counter()
        return self

    def __exit__(self, *_):
        if _TORCH_AVAILABLE and torch.cuda.is_available():
            torch.cuda.synchronize()
        self.elapsed = time.perf_counter() - self.start


@contextmanager
def measure_ttft():
    """
    Yields a _Timer that the caller must stop manually after the first token.

    Usage (streaming loop):
        with measure_ttft() as t:
            first_token = next(stream)
            t.stop()        # call immediately after receiving first token
        ttft = t.elapsed
    """
    t = _Timer()
    t.__enter__()
    yield t
    # Caller is responsible for stopping; if they never called stop() we fall
    # through to __exit__ which records full elapsed.
    t.__exit__(None, None, None)


# ── Aggregation ───────────────────────────────────────────────────────────────

import statistics


def aggregate_runs(
    ttft_runs: list[float],
    throughput_runs: list[float],
    peak_memory_mib: float,
    config: BenchmarkConfig,
    total_output_tokens: int,
    prompt_tokens: int = 0,
) -> BenchmarkResult:
    """
    Compute median TTFT and throughput from per-run lists and return a
    BenchmarkResult.
    """
    return BenchmarkResult(
        backend=config.backend,
        quantization=config.quantization,
        ttft_s=statistics.median(ttft_runs),
        throughput_tok_s=statistics.median(throughput_runs),
        peak_memory_mib=peak_memory_mib,
        total_output_tokens=total_output_tokens,
        num_runs=len(ttft_runs),
        model_id=config.model_id,
        prompt_tokens=prompt_tokens,
        ttft_runs=ttft_runs,
        throughput_runs=throughput_runs,
    )


# ── Convenience: single-call non-streaming measurement ───────────────────────

def measure_generation(
    generate_fn,           # callable() -> (output_text, n_output_tokens)
    config: BenchmarkConfig,
    prompt_tokens: int = 0,
) -> BenchmarkResult:
    """
    Run `generate_fn` config.warm_up_runs + config.num_runs times.
    generate_fn must return (output_text: str, n_output_tokens: int).

    TTFT is approximated as generation_time / n_output_tokens for
    non-streaming backends (conservative lower bound).  For accurate TTFT
    use the streaming helpers below.
    """
    ttft_runs: list[float] = []
    throughput_runs: list[float] = []
    total_tokens = 0

    total_runs = config.warm_up_runs + config.num_runs

    for i in range(total_runs):
        reset_peak_memory()
        t = _Timer()
        with t:
            _, n_tokens = generate_fn()

        total_tokens = n_tokens
        elapsed = t.elapsed

        if i < config.warm_up_runs:
            continue  # discard warm-up

        ttft_approx = elapsed / max(n_tokens, 1)
        throughput = n_tokens / max(elapsed, 1e-9)

        ttft_runs.append(ttft_approx)
        throughput_runs.append(throughput)

    peak_mem = get_peak_memory_mib()

    return aggregate_runs(
        ttft_runs=ttft_runs,
        throughput_runs=throughput_runs,
        peak_memory_mib=peak_mem,
        config=config,
        total_output_tokens=total_tokens,
        prompt_tokens=prompt_tokens,
    )


def measure_streaming_generation(
    stream_fn,             # callable() -> Iterator[str]  (token strings)
    config: BenchmarkConfig,
    prompt_tokens: int = 0,
) -> BenchmarkResult:
    """
    Accurate TTFT measurement using a streaming generator.
    stream_fn() must yield decoded token strings one-by-one.
    """
    ttft_runs: list[float] = []
    throughput_runs: list[float] = []
    total_tokens = 0

    total_runs = config.warm_up_runs + config.num_runs

    for i in range(total_runs):
        reset_peak_memory()

        first_token_time: Optional[float] = None
        n_tokens = 0

        if _TORCH_AVAILABLE and torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()

        for token in stream_fn():
            if first_token_time is None:
                if _TORCH_AVAILABLE and torch.cuda.is_available():
                    torch.cuda.synchronize()
                first_token_time = time.perf_counter() - start
            n_tokens += 1

        if _TORCH_AVAILABLE and torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        total_tokens = n_tokens

        if i < config.warm_up_runs:
            continue

        ttft = first_token_time if first_token_time is not None else elapsed
        throughput = n_tokens / max(elapsed, 1e-9)

        ttft_runs.append(ttft)
        throughput_runs.append(throughput)

    peak_mem = get_peak_memory_mib()

    return aggregate_runs(
        ttft_runs=ttft_runs,
        throughput_runs=throughput_runs,
        peak_memory_mib=peak_mem,
        config=config,
        total_output_tokens=total_tokens,
        prompt_tokens=prompt_tokens,
    )
