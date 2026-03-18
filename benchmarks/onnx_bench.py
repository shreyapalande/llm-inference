"""
onnx_bench.py
─────────────
ONNX Runtime inference benchmark for Mistral-7B-Instruct-v0.2.

Pipeline:
  1. Export the HF model to ONNX via `optimum-cli export onnx` (one-time).
  2. Load the exported ONNX model with OnnxRuntimeModel from optimum.
  3. Measure TTFT (approximated; ONNX RT doesn't stream natively),
     throughput, and peak GPU memory.

ONNX export is GPU-memory-intensive; export is done once and cached.
Quantization for ONNX is handled at export time (--task=text-generation
--quantize int8|fp16).  AWQ is not applicable; NF4 is not supported by ONNX.

Supported quantization strings in BenchmarkConfig:
  fp16    → float16 ONNX model
  int8    → INT8 quantized ONNX model (static quant via OnnxQuantizer)
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

from benchmarks.metrics import (
    BenchmarkConfig,
    BenchmarkResult,
    aggregate_runs,
    reset_peak_memory,
    get_peak_memory_mib,
)

logger = logging.getLogger(__name__)

# Local cache directory for exported ONNX models
_ONNX_CACHE = Path(os.environ.get("ONNX_MODEL_CACHE", "./onnx_models"))

_ONNX_AVAILABLE = False
try:
    import onnxruntime as ort  # type: ignore
    _ONNX_AVAILABLE = True
except ImportError:
    logger.warning("onnxruntime not installed. onnx_bench will be unavailable.")


# ── Export helpers ────────────────────────────────────────────────────────────

def _model_export_dir(config: BenchmarkConfig) -> Path:
    slug = config.model_id.replace("/", "--")
    return _ONNX_CACHE / slug / config.quantization


def export_to_onnx(config: BenchmarkConfig, force: bool = False) -> Path:
    """
    Export HF model to ONNX using optimum.  Skips if already cached.
    Returns the directory containing model.onnx (or decoder_model.onnx).
    """
    export_dir = _model_export_dir(config)
    onnx_file = export_dir / "model.onnx"
    decoder_file = export_dir / "decoder_model.onnx"

    if not force and (onnx_file.exists() or decoder_file.exists()):
        logger.info("ONNX model already cached at %s", export_dir)
        return export_dir

    export_dir.mkdir(parents=True, exist_ok=True)
    quant = config.quantization.lower()

    if quant not in ("fp16", "int8"):
        raise ValueError(
            f"ONNX benchmark supports fp16 and int8 only, got: {quant!r}"
        )

    logger.info("Exporting %s → ONNX (%s) …", config.model_id, quant)

    # optimum-cli export onnx
    import subprocess, sys

    cmd = [
        sys.executable, "-m", "optimum.exporters.onnx",
        "--model", config.model_id,
        "--task", "text-generation-with-past",
        str(export_dir),
    ]
    if quant == "fp16":
        cmd += ["--dtype", "fp16"]

    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    logger.debug("optimum export stdout:\n%s", result.stdout)

    if quant == "int8":
        _quantize_int8(export_dir)

    return export_dir


def _quantize_int8(export_dir: Path) -> None:
    """Apply dynamic INT8 quantization to all .onnx files in export_dir."""
    from onnxruntime.quantization import quantize_dynamic, QuantType  # type: ignore

    for onnx_path in export_dir.glob("*.onnx"):
        quant_path = onnx_path.with_name(onnx_path.stem + "_int8.onnx")
        logger.info("Quantizing %s → %s", onnx_path.name, quant_path.name)
        quantize_dynamic(str(onnx_path), str(quant_path), weight_type=QuantType.QInt8)
        # Replace original with quantized
        onnx_path.unlink()
        quant_path.rename(onnx_path)


# ── Session builder ───────────────────────────────────────────────────────────

def _build_session(model_path: Path, device: str) -> "ort.InferenceSession":
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if device == "cuda"
        else ["CPUExecutionProvider"]
    )
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(model_path), sess_options, providers=providers)


def _find_onnx_file(export_dir: Path) -> Path:
    """Find the primary ONNX model file (prefer decoder_with_past)."""
    priority = [
        "decoder_with_past_model.onnx",
        "decoder_model.onnx",
        "model.onnx",
    ]
    for name in priority:
        p = export_dir / name
        if p.exists():
            return p
    onnx_files = list(export_dir.glob("*.onnx"))
    if onnx_files:
        return onnx_files[0]
    raise FileNotFoundError(f"No .onnx file found in {export_dir}")


# ── Inference loop ────────────────────────────────────────────────────────────

def _run_onnx_inference(session: "ort.InferenceSession", input_ids, attention_mask):
    """
    Greedy decoding loop using ONNX Runtime session.
    Returns (output_token_ids: list[int], elapsed_s: float, ttft_s: float).
    """
    import numpy as np

    input_ids_np = input_ids.numpy().astype(np.int64)
    attn_mask_np = attention_mask.numpy().astype(np.int64)

    generated = []
    past_key_values = None  # For models without KV-cache input, we ignore this

    start = time.perf_counter()
    first_token_time = None

    for _ in range(256):  # max_new_tokens controlled externally
        feed = {
            "input_ids": input_ids_np,
            "attention_mask": attn_mask_np,
        }

        outputs = session.run(None, feed)
        logits = outputs[0]  # shape [batch, seq, vocab]

        next_token = int(logits[0, -1, :].argmax())
        generated.append(next_token)

        if first_token_time is None:
            first_token_time = time.perf_counter() - start

        # Append to input for next step
        import numpy as np
        input_ids_np = np.concatenate(
            [input_ids_np, np.array([[next_token]], dtype=np.int64)], axis=1
        )
        attn_mask_np = np.ones_like(input_ids_np, dtype=np.int64)

        if next_token in (2, 0):  # EOS tokens common to Mistral
            break

    elapsed = time.perf_counter() - start
    ttft = first_token_time or elapsed
    return generated, elapsed, ttft


# ── Public entry point ────────────────────────────────────────────────────────

def run_benchmark(config: BenchmarkConfig | None = None, export: bool = True) -> BenchmarkResult:
    """
    Export (if needed) and benchmark the ONNX model.

    Args:
        config:  BenchmarkConfig with backend='onnx', quantization in {fp16, int8}.
        export:  If False, skip export and expect cached ONNX model.
    """
    if not _ONNX_AVAILABLE:
        raise RuntimeError("onnxruntime is not installed.")

    if config is None:
        config = BenchmarkConfig(backend="onnx", quantization="fp16")

    config.backend = "onnx"

    if config.quantization not in ("fp16", "int8"):
        raise ValueError(
            f"ONNX backend only supports fp16/int8, got: {config.quantization!r}"
        )

    export_dir = _model_export_dir(config)
    if export:
        export_to_onnx(config)

    onnx_file = _find_onnx_file(export_dir)
    logger.info("Loading ONNX session from %s", onnx_file)
    session = _build_session(onnx_file, config.device)

    # Tokenize prompt
    from transformers import AutoTokenizer  # type: ignore
    tokenizer = AutoTokenizer.from_pretrained(config.model_id)
    messages = [{"role": "user", "content": config.prompt}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tokenizer(prompt, return_tensors="pt")
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]
    prompt_tokens = input_ids.shape[-1]

    ttft_runs, throughput_runs = [], []
    total_tokens = 0

    total_runs = config.warm_up_runs + config.num_runs
    for i in range(total_runs):
        reset_peak_memory()
        tokens, elapsed, ttft = _run_onnx_inference(session, input_ids, attention_mask)
        total_tokens = len(tokens)

        if i < config.warm_up_runs:
            continue

        ttft_runs.append(ttft)
        throughput_runs.append(total_tokens / max(elapsed, 1e-9))

    peak_mem = get_peak_memory_mib()

    return aggregate_runs(
        ttft_runs=ttft_runs,
        throughput_runs=throughput_runs,
        peak_memory_mib=peak_mem,
        config=config,
        total_output_tokens=total_tokens,
        prompt_tokens=prompt_tokens,
    )


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json, sys

    logging.basicConfig(level=logging.INFO)
    quant = sys.argv[1] if len(sys.argv) > 1 else "fp16"
    cfg = BenchmarkConfig(backend="onnx", quantization=quant)
    result = run_benchmark(cfg)
    print(json.dumps(result.to_dict(), indent=2))
