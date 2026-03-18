"""
main.py
───────
FastAPI application for the LLM Inference Benchmark Dashboard.

Endpoints
  POST /benchmark          – Enqueue a benchmark job (async, returns job_id)
  GET  /benchmark/{job_id} – Poll job status / retrieve result
  GET  /results            – List all completed results from disk
  GET  /results/latest     – Return the most recent result set
  DELETE /results          – Clear all stored results
  GET  /health             – Health check
"""
from __future__ import annotations

import json
import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.models import (
    BenchmarkRequest,
    BenchmarkRunResponse,
    BenchmarkStatusResponse,
    ResultsListResponse,
)

logger = logging.getLogger(__name__)

# ── App setup ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="LLM Inference Benchmark API",
    description="Benchmark Mistral-7B-Instruct-v0.2 across HF / vLLM / ONNX",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten for production
    allow_methods=["*"],
    allow_headers=["*"],
)

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

# In-memory job store: job_id → {status, result, error}
_jobs: dict[str, dict[str, Any]] = {}
_executor = ThreadPoolExecutor(max_workers=1)  # one GPU job at a time


# ── Background worker ─────────────────────────────────────────────────────────

def _run_benchmark_job(job_id: str, request: BenchmarkRequest) -> None:
    _jobs[job_id]["status"] = "running"
    try:
        from benchmarks.metrics import BenchmarkConfig
        from benchmarks.runner import run_one

        cfg_overrides = {
            "model_id": request.model_id,
            "prompt": request.prompt,
            "max_new_tokens": request.max_new_tokens,
            "num_runs": request.num_runs,
            "warm_up_runs": request.warm_up_runs,
            "device": request.device,
        }

        result = run_one(
            backend=request.backend,
            quantization=request.quantization,
            config_overrides=cfg_overrides,
        )

        result_dict = result.to_dict()
        _jobs[job_id]["status"] = "completed"
        _jobs[job_id]["result"] = result_dict

        # Persist to disk
        out_file = RESULTS_DIR / f"{job_id}.json"
        with open(out_file, "w") as f:
            json.dump(result_dict, f, indent=2)

        # Rebuild latest.json
        _rebuild_latest()

        logger.info("Job %s completed: %.1f tok/s", job_id, result.throughput_tok_s)

    except Exception as exc:
        logger.exception("Job %s failed", job_id)
        _jobs[job_id]["status"] = "failed"
        _jobs[job_id]["error"] = str(exc)


def _rebuild_latest() -> None:
    """Rewrite results/latest.json with all completed results."""
    all_results = []
    for path in sorted(RESULTS_DIR.glob("*.json")):
        if path.name in ("latest.json",):
            continue
        try:
            with open(path) as f:
                data = json.load(f)
            # Handle both flat results and nested result sets
            if "results" in data:
                all_results.extend(data["results"])
            else:
                all_results.append(data)
        except Exception:
            pass
    with open(RESULTS_DIR / "latest.json", "w") as f:
        json.dump({"results": all_results, "total": len(all_results)}, f, indent=2)


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "pending_jobs": sum(
        1 for j in _jobs.values() if j["status"] in ("pending", "running")
    )}


@app.post("/benchmark", response_model=BenchmarkRunResponse, status_code=202)
async def enqueue_benchmark(request: BenchmarkRequest, background_tasks: BackgroundTasks):
    """Enqueue a benchmark job. Returns a job_id to poll for results."""
    job_id = str(uuid.uuid4())
    _jobs[job_id] = {"status": "pending", "result": None, "error": None}
    # Submit to thread pool (GPU operations are blocking)
    _executor.submit(_run_benchmark_job, job_id, request)
    return BenchmarkRunResponse(
        job_id=job_id,
        status="pending",
        message=f"Benchmark job enqueued. Poll GET /benchmark/{job_id} for status.",
    )


@app.get("/benchmark/{job_id}", response_model=BenchmarkStatusResponse)
async def get_benchmark_status(job_id: str):
    if job_id not in _jobs:
        raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found.")
    job = _jobs[job_id]
    return BenchmarkStatusResponse(
        job_id=job_id,
        status=job["status"],
        result=job.get("result"),
        error=job.get("error"),
    )


@app.get("/results", response_model=ResultsListResponse)
async def list_results(backend: str | None = None, quantization: str | None = None):
    """List all completed benchmark results, with optional filtering."""
    all_results = []
    for path in sorted(RESULTS_DIR.glob("*.json")):
        if path.name in ("latest.json",):
            continue
        try:
            with open(path) as f:
                data = json.load(f)
            items = data.get("results", [data])
            for item in items:
                if backend and item.get("backend") != backend:
                    continue
                if quantization and item.get("quantization") != quantization:
                    continue
                all_results.append(item)
        except Exception:
            pass
    return ResultsListResponse(results=all_results, total=len(all_results))


@app.get("/results/latest")
async def get_latest_results():
    """Return the most recent result set (results/latest.json)."""
    latest = RESULTS_DIR / "latest.json"
    if not latest.exists():
        raise HTTPException(status_code=404, detail="No results yet.")
    with open(latest) as f:
        return json.load(f)


@app.delete("/results", status_code=204)
async def clear_results():
    """Delete all stored result files."""
    for path in RESULTS_DIR.glob("*.json"):
        path.unlink(missing_ok=True)
    _jobs.clear()


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    logging.basicConfig(level=logging.INFO)
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=False)
