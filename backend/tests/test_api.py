
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.main import app
from backend.app.database import Base, get_db


@pytest.fixture
def client():
    # Temporary SQLite database used only for tests
    test_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    TestingSessionLocal = sessionmaker(
        autocommit=False,
        autoflush=False,
        bind=test_engine,
    )

    Base.metadata.create_all(bind=test_engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    # Replace the production database dependency
    app.dependency_overrides[get_db] = override_get_db

    try:
        # Starts the application and loads the real ML model
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(bind=test_engine)
        test_engine.dispose()


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_status"] == "loaded"


def test_root_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["application"] == "SentimentOps"


def test_positive_prediction(client):
    response = client.post(
        "/predict",
        json={
            "text": "This movie was absolutely fantastic and wonderful!"
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["sentiment"] == "Positive"
    assert data["label"] == 1
    assert 0 <= data["confidence"] <= 1
    assert data["model_version"] == "1.0.0"


def test_negative_prediction(client):
    response = client.post(
        "/predict",
        json={
            "text": "This movie was terrible and extremely boring. I hated it."
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["sentiment"] == "Negative"
    assert data["label"] == 0
    assert 0 <= data["confidence"] <= 1


def test_prediction_rejects_short_text(client):
    response = client.post(
        "/predict",
        json={"text": "Hi"},
    )

    assert response.status_code == 422


def test_prediction_rejects_long_text(client):
    response = client.post(
        "/predict",
        json={"text": "A" * 10001},
    )

    assert response.status_code == 422


def test_prediction_is_saved_in_history(client):
    client.post(
        "/predict",
        json={
            "text": "This movie was excellent and amazing!"
        },
    )

    response = client.get("/history")

    assert response.status_code == 200

    history = response.json()

    assert len(history) == 1
    assert history[0]["sentiment"] == "Positive"
    assert history[0]["model_version"] == "1.0.0"
    assert "created_at" in history[0]


def test_history_is_empty_initially(client):
    response = client.get("/history")

    assert response.status_code == 200
    assert response.json() == []

def test_dashboard_statistics(client):
    client.post(
        "/predict",
        json={"text": "This movie was absolutely wonderful!"}
    )
    client.post(
        "/predict",
        json={"text": "This movie was terrible and boring!"}
    )

    response = client.get("/stats")

    assert response.status_code == 200

    data = response.json()

    assert data["total_predictions"] == 2
    assert data["positive_predictions"] + data["negative_predictions"] == 2
    assert 0 <= data["positive_percentage"] <= 100
    assert 0 <= data["negative_percentage"] <= 100


def test_history_pagination(client):
    client.post(
        "/predict",
        json={"text": "This movie was excellent!"}
    )
    client.post(
        "/predict",
        json={"text": "This movie was awful!"}
    )

    response = client.get("/history?page=1&page_size=1")

    assert response.status_code == 200

    data = response.json()

    assert len(data["items"]) == 1
    assert data["total"] == 2
    assert data["page"] == 1
    assert data["page_size"] == 1
    assert data["total_pages"] == 2


def test_history_sentiment_filter(client):
    client.post(
        "/predict",
        json={"text": "This movie was fantastic and wonderful!"}
    )
    client.post(
        "/predict",
        json={"text": "This movie was horrible and disappointing!"}
    )

    response = client.get("/history?sentiment=Positive")

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 1
    assert all(
        item["sentiment"] == "Positive"
        for item in data["items"]
    )


def test_csv_export(client):
    client.post(
        "/predict",
        json={"text": "This movie was excellent and amazing!"}
    )

    response = client.get("/history/export")

    assert response.status_code == 200
    assert "text/csv" in response.headers["content-type"]
    assert "Sentiment" in response.text
    assert "Positive" in response.text


def test_model_monitoring(client):
    response = client.get("/monitoring")

    assert response.status_code == 200

    data = response.json()

    assert data["model"]["version"] == "1.0.0"
    assert data["model"]["training_metrics"]["accuracy"] > 0
    assert "average_inference_time_ms" in data["runtime"]