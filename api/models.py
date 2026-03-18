"""
Pydantic request/response models for the FastAPI benchmark API.
"""
from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


class BenchmarkRequest(BaseModel):
    backend: Literal["hf", "vllm", "onnx"] = Field(
        "hf", description="Inference backend"
    )
    quantization: Literal["fp16", "int8", "int4_nf4", "awq"] = Field(
        "fp16", description="Quantization scheme"
    )
    model_id: str = Field(
        "mistralai/Mistral-7B-Instruct-v0.2",
        description="HuggingFace model ID or local path",
    )
    prompt: str = Field(
        "Explain the theory of relativity in simple terms.",
        description="User prompt to benchmark against",
    )
    max_new_tokens: int = Field(256, ge=1, le=2048)
    num_runs: int = Field(3, ge=1, le=10)
    warm_up_runs: int = Field(1, ge=0, le=3)
    device: Literal["cuda", "cpu"] = "cuda"


class BenchmarkRunResponse(BaseModel):
    """Returned immediately when a benchmark job is enqueued."""
    job_id: str
    status: str = "pending"
    message: str


class BenchmarkStatusResponse(BaseModel):
    job_id: str
    status: Literal["pending", "running", "completed", "failed"]
    result: Optional[dict] = None
    error: Optional[str] = None


class ResultsListResponse(BaseModel):
    results: list[dict]
    total: int
