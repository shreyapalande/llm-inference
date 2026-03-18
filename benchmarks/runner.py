"""
runner.py
─────────
Orchestrates the full benchmark suite and persists results to JSON.

Usage:
    python -m benchmarks.runner                    # run all
    python -m benchmarks.runner --backend hf       # single backend
    python -m benchmarks.runner --quant fp16 awq   # specific quants
    python -m benchmarks.runner --out results/     # custom output dir
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from benchmarks.metrics import BenchmarkConfig, BenchmarkResult

logger = logging.getLogger(__name__)

# ── Registry: (backend, quantization) → runner callable ──────────────────────

_RUNNERS: dict[tuple[str, str], str] = {
    # (backend, quant) → dotted module path with a run(config) function
    ("hf", "fp16"):      "benchmarks.quantization.fp16_bench",
    ("hf", "int8"):      "benchmarks.quantization.int8_bench",
    ("hf", "int4_nf4"):  "benchmarks.quantization.int4_nf4_bench",
    ("hf", "awq"):       "benchmarks.quantization.awq_bench",
    ("vllm", "fp16"):    "benchmarks.quantization.fp16_bench",
    ("vllm", "awq"):     "benchmarks.quantization.awq_bench",
    ("onnx", "fp16"):    "benchmarks.quantization.fp16_bench",
    ("onnx", "int8"):    "benchmarks.quantization.int8_bench",
}

VALID_BACKENDS = ("hf", "vllm", "onnx")
VALID_QUANTS   = ("fp16", "int8", "int4_nf4", "awq")


# ── Runner ────────────────────────────────────────────────────────────────────

def run_one(
    backend: str,
    quantization: str,
    config_overrides: Optional[dict] = None,
) -> BenchmarkResult:
    """Run a single (backend, quantization) combination."""
    key = (backend, quantization)
    if key not in _RUNNERS:
        raise ValueError(
            f"Unsupported combination: backend={backend!r}, quant={quantization!r}. "
            f"Valid pairs: {sorted(_RUNNERS)}"
        )

    import importlib
    module = importlib.import_module(_RUNNERS[key])

    overrides = config_overrides or {}
    return module.run(backend=backend, **overrides)


def run_suite(
    backends: list[str] | None = None,
    quants: list[str] | None = None,
    config_overrides: dict | None = None,
    output_dir: str | Path = "results",
) -> list[BenchmarkResult]:
    """
    Run every enabled (backend, quant) combination and save results.

    Args:
        backends:        Subset of VALID_BACKENDS to run. None = all.
        quants:          Subset of VALID_QUANTS to run. None = all.
        config_overrides: Dict of BenchmarkConfig fields to override.
        output_dir:      Directory for JSON result files.
    """
    backends = list(backends or VALID_BACKENDS)
    quants   = list(quants   or VALID_QUANTS)

    targets = [
        (b, q) for (b, q) in _RUNNERS
        if b in backends and q in quants
    ]

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    results: list[BenchmarkResult] = []
    errors: list[dict] = []

    for backend, quant in targets:
        label = f"{backend}/{quant}"
        logger.info("▶ Running %s …", label)
        try:
            result = run_one(backend, quant, config_overrides)
            results.append(result)
            logger.info(
                "✓ %s  TTFT=%.3fs  Throughput=%.1f tok/s  Mem=%.0f MiB",
                label, result.ttft_s, result.throughput_tok_s, result.peak_memory_mib,
            )
        except Exception as exc:
            logger.error("✗ %s failed: %s", label, exc)
            errors.append({"backend": backend, "quantization": quant, "error": str(exc)})

    # Persist
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    results_file = output_path / f"results_{ts}.json"
    payload = {
        "timestamp": ts,
        "results": [r.to_dict() for r in results],
        "errors": errors,
    }
    with open(results_file, "w") as f:
        json.dump(payload, f, indent=2)

    # Also write/overwrite a "latest.json" for the dashboard
    latest_file = output_path / "latest.json"
    with open(latest_file, "w") as f:
        json.dump(payload, f, indent=2)

    logger.info("Results saved → %s", results_file)
    return results


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args():
    p = argparse.ArgumentParser(description="LLM Inference Benchmark Runner")
    p.add_argument("--backend", nargs="+", choices=VALID_BACKENDS,
                   help="Backends to benchmark (default: all)")
    p.add_argument("--quant", nargs="+", choices=VALID_QUANTS,
                   dest="quants", help="Quantization schemes (default: all)")
    p.add_argument("--model", default="mistralai/Mistral-7B-Instruct-v0.2",
                   help="HuggingFace model ID")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--num-runs", type=int, default=3)
    p.add_argument("--warm-up-runs", type=int, default=1)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--out", default="results", help="Output directory")
    p.add_argument("--verbose", "-v", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    overrides = {
        "model_id": args.model,
        "max_new_tokens": args.max_new_tokens,
        "num_runs": args.num_runs,
        "warm_up_runs": args.warm_up_runs,
        "device": args.device,
    }
    run_suite(
        backends=args.backend,
        quants=args.quants,
        config_overrides=overrides,
        output_dir=args.out,
    )
