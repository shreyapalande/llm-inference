"""
hf_baseline.py
──────────────
HuggingFace Transformers baseline benchmark for Mistral-7B-Instruct-v0.2.

Supports FP16 (default), INT8 (load_in_8bit), INT4-NF4 (load_in_4bit /
BitsAndBytesConfig), and AWQ via AutoModelForCausalLM from the quantized
checkpoint.  Quantization variants each live in benchmarks/quantization/ and
simply call run_benchmark() with the appropriate BenchmarkConfig.

Streaming is used for accurate TTFT via TextIteratorStreamer.
"""

from __future__ import annotations

import logging
from typing import Iterator

from benchmarks.metrics import (
    BenchmarkConfig,
    BenchmarkResult,
    measure_streaming_generation,
)

logger = logging.getLogger(__name__)


# ── Model loader ──────────────────────────────────────────────────────────────

def _load_model_and_tokenizer(config: BenchmarkConfig):
    """
    Load tokenizer + model according to config.quantization.
    Returns (model, tokenizer).
    """
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    except ImportError as e:
        raise RuntimeError(f"Required package missing: {e}") from e

    tokenizer = AutoTokenizer.from_pretrained(config.model_id)

    quant = config.quantization.lower()

    if quant == "fp16":
        model = AutoModelForCausalLM.from_pretrained(
            config.model_id,
            torch_dtype=torch.float16,
            device_map=config.device,
        )

    elif quant == "int8":
        bnb_cfg = BitsAndBytesConfig(load_in_8bit=True)
        model = AutoModelForCausalLM.from_pretrained(
            config.model_id,
            quantization_config=bnb_cfg,
            device_map=config.device,
        )

    elif quant == "int4_nf4":
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,   # QLoRA-style nested quantization
        )
        model = AutoModelForCausalLM.from_pretrained(
            config.model_id,
            quantization_config=bnb_cfg,
            device_map=config.device,
        )

    elif quant == "awq":
        # Expects an AWQ-quantized checkpoint, e.g.
        # TheBloke/Mistral-7B-Instruct-v0.2-AWQ
        from awq import AutoAWQForCausalLM  # type: ignore

        model = AutoAWQForCausalLM.from_quantized(
            config.model_id,
            fuse_layers=True,
            trust_remote_code=False,
        )
        # AWQ model is already on GPU; wrap for compatibility
        model = model.model  # unwrap to HF-compatible nn.Module

    else:
        raise ValueError(f"Unknown quantization: {quant!r}")

    model.eval()
    return model, tokenizer


# ── Streaming helper ──────────────────────────────────────────────────────────

def _make_stream_fn(model, tokenizer, config: BenchmarkConfig):
    """
    Return a zero-arg callable that yields decoded token strings one-by-one.
    Uses HF TextIteratorStreamer for accurate TTFT.
    """
    import torch
    import threading
    from transformers import TextIteratorStreamer

    # Build chat-formatted prompt
    messages = [{"role": "user", "content": config.prompt}]
    formatted = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(formatted, return_tensors="pt")
    input_ids = inputs["input_ids"].to(model.device)

    def stream_fn() -> Iterator[str]:
        streamer = TextIteratorStreamer(
            tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        gen_kwargs = dict(
            input_ids=input_ids,
            max_new_tokens=config.max_new_tokens,
            do_sample=False,
            streamer=streamer,
        )
        # Run generation in a background thread so we can iterate the streamer
        thread = threading.Thread(target=model.generate, kwargs=gen_kwargs)
        thread.start()
        for token_text in streamer:
            yield token_text
        thread.join()

    return stream_fn, inputs["input_ids"].shape[-1]


# ── Public entry point ────────────────────────────────────────────────────────

def run_benchmark(config: BenchmarkConfig | None = None) -> BenchmarkResult:
    """
    Load the model, run warm-up + timed iterations, return BenchmarkResult.

    Args:
        config: BenchmarkConfig. Defaults to FP16 baseline if None.
    """
    if config is None:
        config = BenchmarkConfig(backend="hf", quantization="fp16")

    logger.info(
        "HF benchmark | backend=%s quant=%s device=%s",
        config.backend, config.quantization, config.device,
    )

    model, tokenizer = _load_model_and_tokenizer(config)
    stream_fn, prompt_tokens = _make_stream_fn(model, tokenizer, config)

    result = measure_streaming_generation(
        stream_fn=stream_fn,
        config=config,
        prompt_tokens=prompt_tokens,
    )

    # Free GPU memory before returning
    try:
        import torch
        del model
        torch.cuda.empty_cache()
    except Exception:
        pass

    return result


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json, sys

    logging.basicConfig(level=logging.INFO)

    quant = sys.argv[1] if len(sys.argv) > 1 else "fp16"
    cfg = BenchmarkConfig(
        backend="hf",
        quantization=quant,
        max_new_tokens=256,
        num_runs=3,
        warm_up_runs=1,
    )
    result = run_benchmark(cfg)
    print(json.dumps(result.to_dict(), indent=2))
