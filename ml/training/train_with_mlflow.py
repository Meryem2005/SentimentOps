
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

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


# --------------------------------------------------
# 1. Project paths and MLflow configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

CONFIG_PATH = ROOT_DIR / "ml" / "config" / "training.yaml"
CANDIDATE_DIR = ROOT_DIR / "ml" / "candidates"
CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)

MLFLOW_DB = ROOT_DIR / "ml" / "mlflow.db"

REGISTRY_MODEL_NAME = "SentimentOps-LogisticRegression"
MODEL_ARTIFACT_NAME = "sentiment_candidate"


def main():

    # --------------------------------------------------
    # 2. Load configuration
    # --------------------------------------------------

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    model_config = config["model"]
    evaluation_config = config["evaluation"]
    paths = config["paths"]

    train_path = ROOT_DIR / paths["train"]
    test_path = ROOT_DIR / paths["test"]

    # --------------------------------------------------
    # 3. Load datasets
    # --------------------------------------------------

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = train_df["text"]
    y_train = train_df["label"]

    X_test = test_df["text"]
    y_test = test_df["label"]

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    # --------------------------------------------------
    # 4. Configure MLflow
    # --------------------------------------------------

    mlflow.set_tracking_uri(
        f"sqlite:///{MLFLOW_DB.as_posix()}"
    )

    mlflow.set_experiment(config["experiment_name"])

    client = MlflowClient()

    # --------------------------------------------------
    # 5. Start MLflow run
    # --------------------------------------------------

    with mlflow.start_run() as run:

        run_id = run.info.run_id

        # Log training parameters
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

        # --------------------------------------------------
        # 6. Build model
        # --------------------------------------------------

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

        # --------------------------------------------------
        # 7. Train model
        # --------------------------------------------------

        print("\nTraining model...")

        start_time = time.perf_counter()

        model.fit(X_train, y_train)

        training_duration = time.perf_counter() - start_time

        # --------------------------------------------------
        # 8. Evaluate model
        # --------------------------------------------------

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

        print(
            classification_report(
                y_test,
                y_pred,
                target_names=["Negative", "Positive"],
            )
        )

        print("Confusion matrix:")
        print(confusion_matrix(y_test, y_pred))

        # --------------------------------------------------
        # 9. Save candidate model separately
        # --------------------------------------------------

        candidate_path = CANDIDATE_DIR / f"{run_id}.joblib"

        joblib.dump(model, candidate_path)

        # --------------------------------------------------
        # 10. Promotion eligibility decision
        # --------------------------------------------------

        passed = (
            metrics["f1_score"] >= evaluation_config["minimum_f1_score"]
            and metrics["accuracy"] >= evaluation_config["minimum_accuracy"]
        )

        decision = "PASSED" if passed else "REJECTED"

        mlflow.set_tag("promotion_decision", decision)
        mlflow.set_tag("model_version", "candidate")
        mlflow.set_tag("dataset", "stanfordnlp/imdb")

        mlflow.set_tag("registry_model_name", REGISTRY_MODEL_NAME)

        # --------------------------------------------------
        # 11. Log model in MLflow
        # --------------------------------------------------

        signature_input = X_test.head(5).tolist()
        signature_output = model.predict(signature_input)

        signature = infer_signature(
            signature_input,
            signature_output,
        )

        mlflow.sklearn.log_model(
            model,
            name=MODEL_ARTIFACT_NAME,
            signature=signature,
        )

        # --------------------------------------------------
        # 12. Prepare candidate metadata
        # --------------------------------------------------

        metadata = {
            "run_id": run_id,
            "model_name": "SentimentOps Logistic Regression",
            "model_version": "candidate",
            "algorithm": "TF-IDF + Logistic Regression",
            "dataset": "stanfordnlp/imdb",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "metrics": metrics,
            "promotion_decision": decision,
            "candidate_path": str(candidate_path),
            "registry": {
                "model_name": REGISTRY_MODEL_NAME,
                "registered": False,
                "version": None,
                "alias": None,
            },
        }

        metadata_path = CANDIDATE_DIR / f"{run_id}.json"

        # Save metadata before registry operations
        with open(metadata_path, "w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=4)

        # --------------------------------------------------
        # 13. Register only validated candidates
        # --------------------------------------------------

        if passed:

            print("\nCandidate PASSED validation.")
            print("Registering model in MLflow Model Registry...")

            model_uri = f"runs:/{run_id}/{MODEL_ARTIFACT_NAME}"

            registered_model = mlflow.register_model(
                model_uri=model_uri,
                name=REGISTRY_MODEL_NAME,
            )

            model_version = str(registered_model.version)

            # Add information to the registered model version
            client.set_model_version_tag(
                name=REGISTRY_MODEL_NAME,
                version=model_version,
                key="validation_status",
                value="PASSED",
            )

            client.set_model_version_tag(
                name=REGISTRY_MODEL_NAME,
                version=model_version,
                key="dataset",
                value="stanfordnlp/imdb",
            )

            client.set_model_version_tag(
                name=REGISTRY_MODEL_NAME,
                version=model_version,
                key="run_id",
                value=run_id,
            )

            # Assign candidate alias
            # This does NOT change the production model.
            client.set_registered_model_alias(
                name=REGISTRY_MODEL_NAME,
                alias="candidate",
                version=model_version,
            )

            metadata["registry"] = {
                "model_name": REGISTRY_MODEL_NAME,
                "registered": True,
                "version": model_version,
                "alias": "candidate",
            }

            print("\nModel successfully registered.")
            print("Registry name:", REGISTRY_MODEL_NAME)
            print("Registry version:", model_version)
            print("Alias: candidate")

        else:

            print("\nCandidate REJECTED.")
            print("It will not be registered in the Model Registry.")
            print("Production model remains unchanged.")

        # --------------------------------------------------
        # 14. Save final candidate metadata
        # --------------------------------------------------

        with open(metadata_path, "w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=4)

        # --------------------------------------------------
        # 15. Final summary
        # --------------------------------------------------

        print("\n------------------------------------")
        print("MLflow experiment completed.")
        print("------------------------------------")

        print("Run ID:", run_id)
        print("Candidate:", candidate_path)
        print("Decision:", decision)

        if passed:
            print("Registry:", REGISTRY_MODEL_NAME)
            print("Registered version:", model_version)
            print("Alias: candidate")

        print("\nProduction model was NOT modified.")


if __name__ == "__main__":
    main()
