
from pathlib import Path
from datetime import datetime
import json
import joblib
import anyio

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.app.database import get_db
from backend.app.models import PredictionHistory


# =====================================================
# 1. CONFIGURATION DES CHEMINS
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "ml" / "artifacts" / "sentiment_model.joblib"
METADATA_PATH = BASE_DIR / "ml" / "artifacts" / "metadata.json"


# =====================================================
# 2. INITIALISATION DE FASTAPI
# =====================================================

app = FastAPI(
    title="SentimentOps API",
    description="Customer review sentiment classification API",
    version="1.0.0"
)


# =====================================================
# 3. CONFIGURATION CORS
# =====================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =====================================================
# 4. CHARGEMENT DU MODELE
# =====================================================

model = None
metadata = None


@app.on_event("startup")
async def load_model():
    global model, metadata

    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model not found: {MODEL_PATH}")

    if not METADATA_PATH.exists():
        raise RuntimeError(f"Metadata not found: {METADATA_PATH}")

    model = joblib.load(MODEL_PATH)

    metadata_content = await anyio.Path(METADATA_PATH).read_text(encoding="utf-8")
    metadata = json.loads(metadata_content)

    print("Sentiment model loaded successfully!")
    print(f"Model version: {metadata['model_version']}")


# =====================================================
# 5. SCHEMAS PYDANTIC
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


# =====================================================
# 6. ROUTE PRINCIPALE
# =====================================================

@app.get("/", tags=["General"])
async def root():
    return {
        "application": "SentimentOps",
        "status": "running"
    }


# =====================================================
# 7. ROUTE HEALTH CHECK
# =====================================================

@app.get("/health", tags=["Monitoring"])
async def health():
    return {
        "status": "healthy" if model is not None else "unavailable",
        "service": "SentimentOps API",
        "model_status": "loaded" if model is not None else "not_loaded"
    }


# =====================================================
# 8. PREDICTION ET ENREGISTREMENT POSTGRESQL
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

    text = request.text.strip()

    if not text:
        raise HTTPException(
            status_code=422,
            detail="Review text cannot be empty"
        )

    # Effectuer la prédiction
    prediction = int(model.predict([text])[0])
    probabilities = model.predict_proba([text])[0]

    sentiment = "Positive" if prediction == 1 else "Negative"
    confidence = float(probabilities[prediction])

    # Créer un enregistrement
    history = PredictionHistory(
        text=text,
        sentiment=sentiment,
        label=prediction,
        confidence=round(confidence, 4),
        model_version=metadata["model_version"]
    )

    # Enregistrer dans PostgreSQL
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
        text=text,
        sentiment=sentiment,
        label=prediction,
        confidence=round(confidence, 4),
        model_version=metadata["model_version"]
    )


# =====================================================
# 9. CONSULTATION DE L'HISTORIQUE
# =====================================================

@app.get(
    "/history",
    response_model=list[PredictionHistoryResponse],
    tags=["History"]
)
async def get_prediction_history(
    db: Session = Depends(get_db)
):

    history = (
        db.query(PredictionHistory)
        .order_by(PredictionHistory.created_at.desc())
        .limit(50)
        .all()
    )

    return history
