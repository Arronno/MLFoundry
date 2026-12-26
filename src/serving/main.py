"""Serve a trusted MLflow pipeline export without a tracking server."""

import os
from contextlib import asynccontextmanager
from pathlib import Path

import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from .schemas import Customer, Prediction

DEFAULT_MODEL = Path("models/workspace.default.mlfoundry_churn/4")


class ModelMetadata(BaseModel):
    artifact: str
    version: str
    threshold: float = Field(ge=0, le=1)


@asynccontextmanager
async def lifespan(app: FastAPI):
    directory = Path(os.getenv("MODEL_DIR", DEFAULT_MODEL))
    manifest = directory / "metadata.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing {manifest}. Set MODEL_DIR to a trusted MLFoundry export.")
    metadata = ModelMetadata.model_validate_json(manifest.read_text())
    pipeline = mlflow.sklearn.load_model(str((directory / metadata.artifact).resolve()))

    # Reject incompatible exports before the service reports that it is healthy.
    if set(pipeline.feature_names_in_) != set(Customer.model_fields):
        raise ValueError("Model features do not match the customer schema.")
    if list(pipeline.classes_) != [0, 1]:
        raise ValueError("Expected classes 0 (retained) and 1 (churned).")
    app.state.pipeline = pipeline
    app.state.metadata = metadata
    # FastAPI serves requests while this function is paused at yield.
    # Execution resumes here at shutdown, when any cleanup would run.
    yield


app = FastAPI(title="MLFoundry", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "model_version": request.app.state.metadata.version}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer, request: Request):
    pipeline = request.app.state.pipeline
    metadata = request.app.state.metadata
    features = pd.DataFrame([customer.model_dump()], columns=pipeline.feature_names_in_)
    # predict_proba applies the fitted transformations and returns one column per class.
    probability = float(pipeline.predict_proba(features)[0, 1])
    return Prediction(
        churn_probability=probability,
        churn_prediction=probability >= metadata.threshold,
        model_version=metadata.version,
    )
