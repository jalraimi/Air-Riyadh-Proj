from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ---------------------------------------------------------
# Application settings
# ---------------------------------------------------------

MODEL_PATH = Path(
    os.getenv("MODEL_PATH", "models/model.joblib")
)

PREDICTIONS_PATH = Path(
    os.getenv(
        "PREDICTIONS_PATH",
        "data/monitoring/predictions.csv",
    )
)

MODEL_VERSION = os.getenv("MODEL_VERSION", "1.0.0")


# The exact feature order used during model training.
FEATURES = [
    "pm2_5",
    "pm10",
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "hour",
    "day_of_week",
    "pm2_5_lag_1",
    "pm2_5_lag_3",
    "pm2_5_rolling_mean_6",
]


# ---------------------------------------------------------
# Load the model once when the API starts
# ---------------------------------------------------------

def load_model_artifact() -> dict:
    """
    Load and validate the saved model artifact.

    The artifact must contain:
    - pipeline: the trained scikit-learn pipeline
    - threshold: the classification threshold
    """

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model artifact not found at '{MODEL_PATH}'. "
            "Run the training script before starting the API."
        )

    loaded_artifact = joblib.load(MODEL_PATH)

    if not isinstance(loaded_artifact, dict):
        raise TypeError(
            "The model artifact must be saved as a dictionary."
        )

    required_keys = {"pipeline", "threshold"}
    missing_keys = required_keys - loaded_artifact.keys()

    if missing_keys:
        raise ValueError(
            "The model artifact is missing required keys: "
            f"{sorted(missing_keys)}"
        )

    loaded_threshold = float(
        loaded_artifact["threshold"]
    )

    if not 0 <= loaded_threshold <= 1:
        raise ValueError(
            "The classification threshold must be "
            "between 0 and 1."
        )

    return loaded_artifact


artifact = load_model_artifact()

model = artifact["pipeline"]
threshold = float(artifact["threshold"])


# ---------------------------------------------------------
# Create FastAPI application
# ---------------------------------------------------------

app = FastAPI(
    title="Riyadh Air Quality API",
    description=(
        "A prediction API that estimates whether "
        "the next hour in Riyadh will have a high "
        "PM2.5 pollution risk."
    ),
    version=MODEL_VERSION,
)


# ---------------------------------------------------------
# Pydantic request and response schemas
# ---------------------------------------------------------

class PredictionRequest(BaseModel):
    """
    Input features required by the trained model.
    """

    pm2_5: float = Field(
        ge=0,
        le=1000,
        description="Current PM2.5 concentration",
        examples=[25.0],
    )

    pm10: float = Field(
        ge=0,
        le=1500,
        description="Current PM10 concentration",
        examples=[60.0],
    )

    temperature_2m: float = Field(
        ge=-20,
        le=65,
        description="Temperature at two meters",
        examples=[32.0],
    )

    relative_humidity_2m: float = Field(
        ge=0,
        le=100,
        description="Relative humidity percentage",
        examples=[25.0],
    )

    wind_speed_10m: float = Field(
        ge=0,
        le=200,
        description="Wind speed at ten meters",
        examples=[12.0],
    )

    hour: int = Field(
        ge=0,
        le=23,
        description="Hour of the day",
        examples=[12],
    )

    day_of_week: int = Field(
        ge=0,
        le=6,
        description=(
            "Day of the week where Monday is 0 "
            "and Sunday is 6"
        ),
        examples=[2],
    )

    pm2_5_lag_1: float = Field(
        ge=0,
        le=1000,
        description="PM2.5 value one hour ago",
        examples=[24.0],
    )

    pm2_5_lag_3: float = Field(
        ge=0,
        le=1000,
        description="PM2.5 value three hours ago",
        examples=[22.0],
    )

    pm2_5_rolling_mean_6: float = Field(
        ge=0,
        le=1000,
        description=(
            "Average PM2.5 value during the "
            "previous six hours"
        ),
        examples=[23.0],
    )


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    model_version: str
    threshold: float
    model_type: str
    features: list[str]


class PredictionResponse(BaseModel):
    request_id: str
    prediction: int
    probability: float
    risk_level: str
    model_version: str
    threshold: float


# ---------------------------------------------------------
# Helper functions
# ---------------------------------------------------------

def create_input_frame(
    request: PredictionRequest,
) -> pd.DataFrame:
    """
    Convert the validated request into a DataFrame
    with the exact feature order used during training.
    """

    request_data = request.model_dump()

    return pd.DataFrame(
        [[request_data[feature] for feature in FEATURES]],
        columns=FEATURES,
    )


def save_prediction_log(
    input_frame: pd.DataFrame,
    request_id: str,
    probability: float,
    prediction: int,
) -> None:
    """
    Append the request and prediction results
    to the monitoring CSV file.
    """

    PREDICTIONS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    log_row = input_frame.copy()

    log_row["request_id"] = request_id
    log_row["probability"] = probability
    log_row["prediction"] = prediction
    log_row["risk_level"] = (
        "high" if prediction == 1 else "normal"
    )
    log_row["model_version"] = MODEL_VERSION
    log_row["threshold"] = threshold
    log_row["timestamp"] = datetime.now(
        UTC
    ).isoformat()

    file_exists = PREDICTIONS_PATH.exists()

    log_row.to_csv(
        PREDICTIONS_PATH,
        mode="a",
        header=not file_exists,
        index=False,
    )


# ---------------------------------------------------------
# API endpoints
# ---------------------------------------------------------

@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
)
def health() -> HealthResponse:
    """
    Check whether the API is running
    and the model is loaded.
    """

    return HealthResponse(
        status="ok",
        model_loaded=model is not None,
    )


@app.get(
    "/model-info",
    response_model=ModelInfoResponse,
    tags=["Model"],
)
def model_info() -> ModelInfoResponse:
    """
    Return information about the deployed model.
    """

    return ModelInfoResponse(
        model_version=MODEL_VERSION,
        threshold=threshold,
        model_type=type(model).__name__,
        features=FEATURES,
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Prediction"],
)
def predict(
    request: PredictionRequest,
) -> PredictionResponse:
    """
    Predict whether next-hour pollution risk is high.
    """

    request_id = str(uuid4())

    try:
        input_frame = create_input_frame(request)

        probabilities = model.predict_proba(
            input_frame
        )

        probability = float(
            probabilities[:, 1][0]
        )

        prediction = int(
            probability >= threshold
        )

        risk_level = (
            "high"
            if prediction == 1
            else "normal"
        )

        save_prediction_log(
            input_frame=input_frame,
            request_id=request_id,
            probability=probability,
            prediction=prediction,
        )

        return PredictionResponse(
            request_id=request_id,
            prediction=prediction,
            probability=probability,
            risk_level=risk_level,
            model_version=MODEL_VERSION,
            threshold=threshold,
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=(
                "Prediction failed due to an "
                f"internal error: {error}"
            ),
        ) from error