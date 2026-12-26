
import time
import json
import joblib
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Paths
DATA_DIR = Path("ml/data/processed")
ARTIFACT_DIR = Path("ml/artifacts")
EVALUATION_DIR = Path("ml/evaluation")

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
EVALUATION_DIR.mkdir(parents=True, exist_ok=True)

# Load datasets
train_df = pd.read_csv(DATA_DIR / "train.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")

X_train = train_df["text"]
y_train = train_df["label"]

X_test = test_df["text"]
y_test = test_df["label"]

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# Build ML pipeline
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=30000,
            ngram_range=(1, 2),
            stop_words="english",
            min_df=2
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            random_state=42
        )
    )
])

# Train and measure duration
print("\nTraining model...")
start_time = time.perf_counter()

model.fit(X_train, y_train)

training_duration = time.perf_counter() - start_time

# Evaluate
print("\nEvaluating model...")
y_pred = model.predict(X_test)

metrics = {
    "accuracy": float(accuracy_score(y_test, y_pred)),
    "precision": float(precision_score(y_test, y_pred)),
    "recall": float(recall_score(y_test, y_pred)),
    "f1_score": float(f1_score(y_test, y_pred)),
    "training_duration_seconds": round(training_duration, 3),
    "train_samples": len(X_train),
    "test_samples": len(X_test)
}

print("\nClassification report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Negative", "Positive"]
))

print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nMetrics:")
print(json.dumps(metrics, indent=4))

# Save model
model_path = ARTIFACT_DIR / "sentiment_model.joblib"
joblib.dump(model, model_path)

# Model metadata
metadata = {
    "model_name": "SentimentOps Logistic Regression",
    "model_version": "1.0.0",
    "algorithm": "TF-IDF + Logistic Regression",
    "dataset": "stanfordnlp/imdb",
    "created_at": datetime.now(timezone.utc).isoformat(),
    "metrics": metrics
}

with open(ARTIFACT_DIR / "metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=4)

# Save evaluation metrics
with open(EVALUATION_DIR / "metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=4)

print("\nModel saved:", model_path)
print("Metadata saved:", ARTIFACT_DIR / "metadata.json")
print("Training completed successfully!")
