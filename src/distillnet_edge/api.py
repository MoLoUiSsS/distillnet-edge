"""FastAPI service exposing the quantized INT8 TinyML backoff model."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from distillnet_edge.config import ACTION_BE, ACTION_NAMES, DEFAULT_MODEL_DIR, FEATURE_COLUMNS
from distillnet_edge.models import QuantizedStudentModel


class NodeTelemetryRequest(BaseModel):
    rssi_dbm: float = Field(..., ge=-120.0, le=10.0)
    snr_db: float = Field(..., ge=-30.0, le=60.0)
    cca_busy_ratio: float = Field(..., ge=0.0, le=1.0)
    queue_fill_ratio: float = Field(..., ge=0.0, le=1.0)
    recent_retries: float = Field(..., ge=0.0, le=10.0)
    rssi_trend_db: float = 0.0
    battery_mv: float = Field(..., ge=1800.0, le=4200.0)
    inter_tx_ms: float = Field(..., ge=1.0, le=60000.0)


class BackoffDecisionResponse(BaseModel):
    action_id: int
    action_name: str
    backoff_exponent: int
    logits: list[float]


@lru_cache(maxsize=1)
def load_quantized_model(model_path: str | None = None) -> QuantizedStudentModel:
    path = Path(model_path) if model_path else DEFAULT_MODEL_DIR / "quantized_student.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Quantized model not found at {path}. Run `distillnet-train` first."
        )
    return QuantizedStudentModel.from_dict(json.loads(path.read_text(encoding="utf-8")))


def create_app(model_path: Path | None = None) -> FastAPI:
    app = FastAPI(
        title="DistillNet-Edge TinyML API",
        version="0.1.0",
        description="Simulates on-node INT8 StudentNet autonomous CSMA/CA backoff decisions.",
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/model-info")
    def model_info() -> dict[str, Any]:
        try:
            model = load_quantized_model(str(model_path) if model_path else None)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {
            "features": FEATURE_COLUMNS,
            "actions": ACTION_NAMES,
            "int8_total_bytes": model.weight_bytes,
        }

    @app.post("/predict", response_model=BackoffDecisionResponse)
    def predict(req: NodeTelemetryRequest) -> BackoffDecisionResponse:
        try:
            model = load_quantized_model(str(model_path) if model_path else None)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        data = req.model_dump()
        vec = np.array([[data[col] for col in FEATURE_COLUMNS]], dtype=np.float32)
        logits = model.predict_logits(vec)[0]
        action_id = int(np.argmax(logits))
        return BackoffDecisionResponse(
            action_id=action_id,
            action_name=ACTION_NAMES[action_id],
            backoff_exponent=ACTION_BE[action_id],
            logits=[round(float(v), 4) for v in logits],
        )

    return app
