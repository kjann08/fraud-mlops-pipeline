"""FastAPI service that scores a transaction for fraud.

Run: uvicorn app.main:app --reload   then open http://localhost:8000/docs
"""
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.data import FEATURES


class Transaction(BaseModel):
    amount: float = Field(gt=0, description="Transaction amount in rupees")
    hour: int = Field(ge=0, le=23)
    is_new_device: int = Field(ge=0, le=1)
    txn_last_hour: int = Field(ge=0)
    distance_from_home_km: float = Field(ge=0)
    merchant_risk: float = Field(ge=0, le=1)


class Prediction(BaseModel):
    fraud_probability: float
    is_fraud: bool
    threshold: float


def create_app(model_path: str | None = None, threshold: float = 0.5) -> FastAPI:
    path = model_path or os.getenv("MODEL_PATH", "models/model.joblib")
    state = {"model": None}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if Path(path).exists():
            state["model"] = joblib.load(path)
        yield

    app = FastAPI(title="Fraud Scoring API (simulated data)", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ok", "model_loaded": state["model"] is not None}

    @app.post("/predict", response_model=Prediction)
    def predict(txn: Transaction):
        if state["model"] is None:
            raise HTTPException(status_code=503, detail="Model not loaded. Run python -m src.train first.")
        row = pd.DataFrame([txn.model_dump()])[FEATURES]
        proba = float(state["model"].predict_proba(row)[0, 1])
        return Prediction(
            fraud_probability=round(proba, 4), is_fraud=proba >= threshold, threshold=threshold
        )

    return app


app = create_app()
