"""FastAPI service for ChurnGuard. The Streamlit client talks to this API over HTTP."""
from __future__ import annotations

import hmac
import json
import logging
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse

load_dotenv()

from app.predictor import ChurnPredictor
from app.schemas import CustomerInput, PredictionResponse


class JsonFormatter(logging.Formatter):
    def format(self, record):
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "message": record.getMessage(),
        }
        for field in ("event", "request_id", "method", "path", "status_code", "duration_ms", "label", "risk_level", "error_type"):
            if hasattr(record, field):
                payload[field] = getattr(record, field)
        return json.dumps(payload, default=str)


logger = logging.getLogger("churnguard")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


class PredictionHistory:
    def __init__(self, path: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = Lock()

    def append(self, record: dict):
        with self.lock:
            with self.path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record, default=str) + "\n")


def create_app(predictor=None, api_key: str | None = None) -> FastAPI:
    application = FastAPI(
        title="ChurnGuard API",
        description="Customer churn risk scoring with local SHAP explanations.",
        version="1.0.0",
    )
    application.state.predictor = predictor
    application.state.api_key = api_key if api_key is not None else os.getenv("API_KEY")
    application.state.model_path = os.getenv("MODEL_PATH", "models/churnguard_latest.joblib")
    application.state.history = PredictionHistory(os.getenv("PREDICTION_LOG_PATH", "logs/predictions.jsonl"))

    @application.middleware("http")
    async def request_logging(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = request_id
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception as exc:
            logger.exception(
                "request_failed",
                extra={"event": "request_failed", "request_id": request_id,
                       "method": request.method, "path": request.url.path,
                       "error_type": type(exc).__name__},
            )
            raise
        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "request_complete",
            extra={"event": "request_complete", "request_id": request_id,
                   "method": request.method, "path": request.url.path,
                   "status_code": response.status_code, "duration_ms": duration_ms},
        )
        return response

    def require_api_key(supplied_key: str | None):
        expected = application.state.api_key
        if not expected:
            raise HTTPException(status_code=503, detail="API key is not configured on the server.")
        if not supplied_key or not hmac.compare_digest(str(supplied_key), str(expected)):
            logger.warning("authentication_failed", extra={"event": "authentication_failed"})
            raise HTTPException(status_code=401, detail="Invalid or missing API key.")

    def get_predictor():
        if application.state.predictor is None:
            model_path = Path(application.state.model_path)
            if not model_path.exists():
                raise HTTPException(
                    status_code=503,
                    detail=f"Model artifact not found at {model_path}. Train the model before starting the API.",
                )
            try:
                application.state.predictor = ChurnPredictor(str(model_path))
            except Exception as exc:
                logger.exception("model_load_failed", extra={"event": "model_load_failed", "error_type": type(exc).__name__})
                raise HTTPException(status_code=503, detail="Model artifact could not be loaded. Check the artifact and dependency versions.") from exc
        return application.state.predictor

    @application.get("/health")
    def health():
        model_loaded = application.state.predictor is not None
        artifact_present = Path(application.state.model_path).exists()
        return {
            "status": "ok",
            "model_loaded": bool(model_loaded),
            "model_artifact_present": bool(artifact_present),
            "service": "ChurnGuard",
        }

    @application.post("/predict", response_model=PredictionResponse)
    def predict(request: Request, customer: CustomerInput, x_api_key: str | None = Header(default=None, alias="X-API-Key")):
        require_api_key(x_api_key)
        request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        features = customer.feature_dict()
        predictor_instance = get_predictor()
        try:
            result = predictor_instance.predict(features)
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=422, detail=f"Invalid customer input: {exc}") from exc
        response = {**result, "request_id": request_id}
        # Do not log the customerID. Keep only model inputs needed for monitoring.
        application.state.history.append({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "request_id": request_id,
            "features": features,
            "response": result,
        })
        logger.info(
            "prediction_created",
            extra={"event": "prediction_created", "request_id": request_id,
                   "label": result["predicted_label"], "risk_level": result["risk_level"]},
        )
        return response

    @application.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

    return application


app = create_app()
