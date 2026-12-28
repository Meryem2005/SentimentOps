
from pathlib import Path
from datetime import datetime
from time import perf_counter
from io import StringIO
import csv
import json
import joblib
import anyio
import hashlib
import yaml

from fastapi import FastAPI, HTTPException, Depends, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from sqlalchemy import func, case, text

from backend.app.database import get_db
from backend.app.models import PredictionHistory


# =====================================================
# 1. CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "ml" / "artifacts" / "sentiment_model.joblib"
METADATA_PATH = BASE_DIR / "ml" / "artifacts" / "metadata.json"

app = FastAPI(
    title="SentimentOps API",
    description="Machine Learning Sentiment Analysis and MLOps Monitoring API",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:8081"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =====================================================
# 2. MODEL AND RUNTIME METRICS
# =====================================================

model = None
metadata = None

runtime_metrics = {
    "total_requests": 0,
    "total_inference_time_ms": 0.0,
    "last_inference_time_ms": 0.0
}


@app.on_event("startup")
async def load_model():
    global model, metadata

    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model not found: {MODEL_PATH}")

    if not METADATA_PATH.exists():
        raise RuntimeError(f"Metadata not found: {METADATA_PATH}")

    model = joblib.load(MODEL_PATH)

    metadata_content = await anyio.Path(METADATA_PATH).read_text(
        encoding="utf-8"
    )
    metadata = json.loads(metadata_content)

    print("Sentiment model loaded successfully!")
    print(f"Model version: {metadata['model_version']}")


# =====================================================
# 3. PYDANTIC SCHEMAS
# =====================================================

class PredictionRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=3,
        max_length=10000,
        description="Customer review text"
    )


class PredictionResponse(BaseModel):
    text: str
    sentiment: str
    label: int
    confidence: float
    model_version: str


class PredictionHistoryResponse(BaseModel):
    id: int
    text: str
    sentiment: str
    label: int
    confidence: float
    model_version: str
    created_at: datetime

    class Config:
        from_attributes = True


def serialize_history(record):
    return PredictionHistoryResponse.model_validate(record).model_dump(
        mode="json"
    )


# =====================================================
# 4. GENERAL ROUTES
# =====================================================

@app.get("/", tags=["General"])
async def root():
    return {
        "application": "SentimentOps",
        "version": app.version,
        "status": "running"
    }


# =====================================================
# MODEL CARD
# =====================================================

@app.get("/model-card", tags=["Machine Learning"])
async def get_model_card():
    if model is None or metadata is None:
        raise HTTPException(
            status_code=503,
            detail="ML model is not available"
        )

    metrics = metadata.get("metrics", {})
    
    
    training_config = {}

    config_path = BASE_DIR / "ml" / "config" / "training.yaml"

    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as file:
            config = yaml.safe_load(file) or {}
            training_config = config.get("model", {})

    # Load metadata for the currently DVC-tracked dataset version.
    # This does not assert that this dataset version trained the production model.
    dataset_metadata = {}
    dataset_metadata_path = (
        BASE_DIR / "ml" / "artifacts" / "dataset_metadata.json"
    )

    if dataset_metadata_path.exists():
        with open(dataset_metadata_path, "r", encoding="utf-8") as file:
            dataset_metadata = json.load(file)

    # Calculate SHA-256 hash of the production model file
    model_hash = hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()

    return {
        "model": {
            "name": metadata.get("model_name"),
            "version": metadata.get("model_version"),
            "algorithm": metadata.get("algorithm"),
            "dataset": metadata.get("dataset"),
            "created_at": metadata.get("created_at"),
            "sha256": model_hash,
            "status": "loaded"
        },
        "performance": {
            "accuracy": metrics.get("accuracy"),
            "precision": metrics.get("precision"),
            "recall": metrics.get("recall"),
            "f1_score": metrics.get("f1_score"),
            "training_duration_seconds": metrics.get(
                "training_duration_seconds"
            ),
            "train_samples": metrics.get("train_samples"),
            "test_samples": metrics.get("test_samples")
        },
        "hyperparameters": {
            "max_features": training_config.get("max_features"),
            "ngram_range": training_config.get("ngram_range"),
            "stop_words": training_config.get("stop_words"),
            "min_df": training_config.get("min_df"),
            "max_iter": training_config.get("max_iter"),
            "random_state": training_config.get("random_state")
        },
        "dataset_provenance": dataset_metadata
    }


# =====================================================
# 5. HEALTH CHECK
# =====================================================

@app.get("/health", tags=["Monitoring"])
async def health(db: Session = Depends(get_db)):
    database_status = "healthy"

    try:
        db.execute(text("SELECT 1"))
    except Exception:
        database_status = "unavailable"

    model_status = "loaded" if model is not None else "not_loaded"

    overall_status = (
        "healthy"
        if model_status == "loaded" and database_status == "healthy"
        else "degraded"
    )

    return {
        "status": overall_status,
        "service": "SentimentOps API",
        "model_status": model_status,
        "database_status": database_status
    }


# =====================================================
# 6. SENTIMENT PREDICTION
# =====================================================

@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Machine Learning"]
)
async def predict(
    request: PredictionRequest,
    db: Session = Depends(get_db)
):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="ML model is not available"
        )

    review_text = request.text.strip()

    if len(review_text) < 3:
        raise HTTPException(
            status_code=422,
            detail="Review text must contain at least 3 characters"
        )

    start_time = perf_counter()

    try:
        prediction = int(model.predict([review_text])[0])
        probabilities = model.predict_proba([review_text])[0]
        confidence = float(probabilities[prediction])

    except Exception as error:
        print(f"Model inference error: {error}")
        raise HTTPException(
            status_code=500,
            detail="Prediction failed"
        )

    inference_time_ms = (perf_counter() - start_time) * 1000

    runtime_metrics["total_requests"] += 1
    runtime_metrics["total_inference_time_ms"] += inference_time_ms
    runtime_metrics["last_inference_time_ms"] = inference_time_ms

    sentiment = "Positive" if prediction == 1 else "Negative"

    history = PredictionHistory(
        text=review_text,
        sentiment=sentiment,
        label=prediction,
        confidence=round(confidence, 4),
        model_version=metadata["model_version"]
    )

    try:
        db.add(history)
        db.commit()
        db.refresh(history)

        print(f"Prediction saved successfully. ID: {history.id}")

    except Exception as error:
        db.rollback()
        print(f"Database error: {error}")

        raise HTTPException(
            status_code=500,
            detail="Could not save prediction history"
        )

    return PredictionResponse(
        text=review_text,
        sentiment=sentiment,
        label=prediction,
        confidence=round(confidence, 4),
        model_version=metadata["model_version"]
    )


# =====================================================
# 7. DASHBOARD STATISTICS
# =====================================================

@app.get("/stats", tags=["Analytics"])
async def get_statistics(db: Session = Depends(get_db)):

    result = db.query(
        func.count(PredictionHistory.id).label("total"),
        func.sum(
            case((PredictionHistory.label == 1, 1), else_=0)
        ).label("positive"),
        func.sum(
            case((PredictionHistory.label == 0, 1), else_=0)
        ).label("negative"),
        func.avg(PredictionHistory.confidence).label("average_confidence")
    ).one()

    total = result.total or 0
    positive = result.positive or 0
    negative = result.negative or 0

    return {
        "total_predictions": total,
        "positive_predictions": positive,
        "negative_predictions": negative,
        "positive_percentage": round(
            positive / total * 100, 2
        ) if total else 0,
        "negative_percentage": round(
            negative / total * 100, 2
        ) if total else 0,
        "average_confidence": round(
            float(result.average_confidence), 4
        ) if result.average_confidence is not None else 0
    }


# =====================================================
# 8. PREDICTION HISTORY
# =====================================================

@app.get("/history", tags=["History"])
async def get_prediction_history(
    q: str | None = Query(default=None, max_length=200),
    sentiment: str | None = Query(default=None),
    page: int | None = Query(default=None, ge=1),
    page_size: int | None = Query(default=None, ge=1, le=100),
    sort: str = Query(default="desc", pattern="^(asc|desc)$"),
    db: Session = Depends(get_db)
):
    query = db.query(PredictionHistory)

    if q and q.strip():
        query = query.filter(
            PredictionHistory.text.ilike(f"%{q.strip()}%")
        )

    if sentiment:
        normalized_sentiment = sentiment.strip().capitalize()

        if normalized_sentiment not in ["Positive", "Negative"]:
            raise HTTPException(
                status_code=400,
                detail="Sentiment must be Positive or Negative"
            )

        query = query.filter(
            PredictionHistory.sentiment == normalized_sentiment
        )

    if sort == "asc":
        query = query.order_by(PredictionHistory.created_at.asc())
    else:
        query = query.order_by(PredictionHistory.created_at.desc())

    # Backward compatibility: the existing frontend receives a list
    # when it calls GET /history without pagination parameters.
    if page is None and page_size is None and not q and not sentiment:
        records = query.limit(50).all()
        return [serialize_history(record) for record in records]

    total = query.count()
    current_page = page or 1
    current_page_size = page_size or 10

    records = (
        query
        .offset((current_page - 1) * current_page_size)
        .limit(current_page_size)
        .all()
    )

    total_pages = (
        (total + current_page_size - 1) // current_page_size
    )

    return {
        "items": [serialize_history(record) for record in records],
        "total": total,
        "page": current_page,
        "page_size": current_page_size,
        "total_pages": total_pages
    }


# =====================================================
# 9. EXPORT HISTORY TO CSV
# =====================================================

@app.get("/history/export", tags=["History"])
async def export_history_csv(
    q: str | None = Query(default=None, max_length=200),
    sentiment: str | None = Query(default=None),
    db: Session = Depends(get_db)
):
    query = db.query(PredictionHistory)

    if q and q.strip():
        query = query.filter(
            PredictionHistory.text.ilike(f"%{q.strip()}%")
        )

    if sentiment:
        normalized_sentiment = sentiment.strip().capitalize()

        if normalized_sentiment not in ["Positive", "Negative"]:
            raise HTTPException(
                status_code=400,
                detail="Sentiment must be Positive or Negative"
            )

        query = query.filter(
            PredictionHistory.sentiment == normalized_sentiment
        )

    records = query.order_by(
        PredictionHistory.created_at.desc()
    ).all()

    output = StringIO()
    writer = csv.writer(output)

    writer.writerow([
        "ID",
        "Text",
        "Sentiment",
        "Label",
        "Confidence",
        "Model Version",
        "Created At"
    ])

    for record in records:
        writer.writerow([
            record.id,
            record.text,
            record.sentiment,
            record.label,
            record.confidence,
            record.model_version,
            record.created_at.isoformat()
        ])

    output.seek(0)

    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={
            "Content-Disposition": "attachment; filename=sentimentops_history.csv"
        }
    )


# =====================================================
# 10. MODEL MONITORING
# =====================================================

@app.get("/monitoring", tags=["Monitoring"])
async def get_model_monitoring(db: Session = Depends(get_db)):

    statistics = await get_statistics(db)

    total_requests = runtime_metrics["total_requests"]

    average_inference_time = (
        runtime_metrics["total_inference_time_ms"] / total_requests
        if total_requests else 0
    )

    model_metrics = metadata.get("metrics", {}) if metadata else {}

    return {
        "model": {
            "name": metadata.get("model_name") if metadata else None,
            "version": metadata.get("model_version") if metadata else None,
            "algorithm": metadata.get("algorithm") if metadata else None,
            "dataset": metadata.get("dataset") if metadata else None,
            "created_at": metadata.get("created_at") if metadata else None,
            "training_metrics": model_metrics
        },
        "runtime": {
            "total_requests_since_restart": total_requests,
            "average_inference_time_ms": round(
                average_inference_time, 4
            ),
            "last_inference_time_ms": round(
                runtime_metrics["last_inference_time_ms"], 4
            )
        },
        "predictions": statistics
    }
