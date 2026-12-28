from mlflow.models import infer_signature
import json
import time
import yaml
import joblib
import mlflow
import mlflow.sklearn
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
    confusion_matrix,
)

ROOT_DIR = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT_DIR / "ml" / "config" / "training.yaml"
CANDIDATE_DIR = ROOT_DIR / "ml" / "candidates"
CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)


def main():
    # 1. Load configuration
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    model_config = config["model"]
    evaluation_config = config["evaluation"]
    paths = config["paths"]

    train_path = ROOT_DIR / paths["train"]
    test_path = ROOT_DIR / paths["test"]

    # 2. Load datasets
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = train_df["text"]
    y_train = train_df["label"]
    X_test = test_df["text"]
    y_test = test_df["label"]

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    # 3. Configure MLflow
    mlflow_db = ROOT_DIR / "ml" / "mlflow.db"

    mlflow.set_tracking_uri(
    	f"sqlite:///{mlflow_db.as_posix()}"
    )
    mlflow.set_experiment(config["experiment_name"])

    with mlflow.start_run() as run:
        # 4. Log parameters
        params = {
            "max_features": model_config["max_features"],
            "ngram_range": str(tuple(model_config["ngram_range"])),
            "stop_words": model_config["stop_words"],
            "min_df": model_config["min_df"],
            "max_iter": model_config["max_iter"],
            "random_state": model_config["random_state"],
            "train_samples": len(X_train),
            "test_samples": len(X_test),
        }
        mlflow.log_params(params)

        # 5. Build model
        model = Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=model_config["max_features"],
                    ngram_range=tuple(model_config["ngram_range"]),
                    stop_words=model_config["stop_words"],
                    min_df=model_config["min_df"],
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=model_config["max_iter"],
                    random_state=model_config["random_state"],
                ),
            ),
        ])

        # 6. Train and measure duration
        print("\nTraining model...")
        start_time = time.perf_counter()
        model.fit(X_train, y_train)
        training_duration = time.perf_counter() - start_time

        # 7. Evaluate
        print("\nEvaluating model...")
        y_pred = model.predict(X_test)

        metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred)),
            "recall": float(recall_score(y_test, y_pred)),
            "f1_score": float(f1_score(y_test, y_pred)),
            "training_duration_seconds": round(training_duration, 3),
        }

        mlflow.log_metrics(metrics)

        print("\nMetrics:")
        print(json.dumps(metrics, indent=4))

        print("\nClassification report:")
        print(classification_report(
            y_test,
            y_pred,
            target_names=["Negative", "Positive"],
        ))

        print("Confusion matrix:")
        print(confusion_matrix(y_test, y_pred))

        # 8. Save candidate separately
        candidate_path = CANDIDATE_DIR / f"{run.info.run_id}.joblib"
        joblib.dump(model, candidate_path)

        # 9. Promotion decision
        passed = (
            metrics["f1_score"] >= evaluation_config["minimum_f1_score"]
            and metrics["accuracy"] >= evaluation_config["minimum_accuracy"]
        )

        decision = "PASSED" if passed else "REJECTED"

        mlflow.set_tag("promotion_decision", decision)
        mlflow.set_tag("model_version", "candidate")
        mlflow.set_tag("dataset", "stanfordnlp/imdb")

        # 10. Log model in MLflow
        signature_input = X_test.head(5).tolist()
        signature_output = model.predict(signature_input)

        signature = infer_signature(
            signature_input,
            signature_output
        )

        mlflow.sklearn.log_model(
            model,
            name="sentiment_candidate",
            signature=signature,
        )

        # 11. Candidate metadata
        metadata = {
            "run_id": run.info.run_id,
            "model_name": "SentimentOps Logistic Regression",
            "model_version": "candidate",
            "algorithm": "TF-IDF + Logistic Regression",
            "dataset": "stanfordnlp/imdb",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "metrics": metrics,
            "promotion_decision": decision,
            "candidate_path": str(candidate_path),
        }

        metadata_path = CANDIDATE_DIR / f"{run.info.run_id}.json"
        with open(metadata_path, "w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=4)

        print("\nMLflow run ID:", run.info.run_id)
        print("Candidate saved:", candidate_path)
        print("Promotion decision:", decision)

        if not passed:
            print("Candidate rejected. Production model was not modified.")
        else:
            print("Candidate passed validation. Production model was not modified yet.")

    print("\nMLflow experiment completed successfully.")


if __name__ == "__main__":
    main()
