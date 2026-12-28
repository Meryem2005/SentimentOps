
import argparse
import hashlib
import json
import os
import shutil

from datetime import datetime
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import yaml

from mlflow.tracking import MlflowClient


# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

CONFIG_PATH = ROOT_DIR / "ml" / "config" / "training.yaml"
MLFLOW_DB = ROOT_DIR / "ml" / "mlflow.db"

CANDIDATE_DIR = ROOT_DIR / "ml" / "candidates"
BACKUP_DIR = ROOT_DIR / "ml" / "backups" / "production"

MODEL_PATH = ROOT_DIR / "ml" / "artifacts" / "sentiment_model.joblib"
METADATA_PATH = ROOT_DIR / "ml" / "artifacts" / "metadata.json"

REGISTRY_MODEL_NAME = "SentimentOps-LogisticRegression"


# =====================================================
# 2. HELPER FUNCTIONS
# =====================================================

def calculate_sha256(path):
    sha256 = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)



# =====================================================
# 3. PROMOTION
# =====================================================

def promote_model(version, confirm=False):

    # Configure MLflow
    tracking_uri = f"sqlite:///{MLFLOW_DB.as_posix()}"

    mlflow.set_tracking_uri(tracking_uri)

    client = MlflowClient(tracking_uri=tracking_uri)

    print("\n====================================")
    print("SENTIMENTOPS MODEL PROMOTION")
    print("====================================")

    # -------------------------------------------------
    # 3.1 Retrieve registered model version
    # -------------------------------------------------

    print("\nChecking registered model...")

    registered_version = client.get_model_version(
        name=REGISTRY_MODEL_NAME,
        version=str(version),
    )

    if registered_version.status != "READY":
        raise RuntimeError(
            f"Promotion refused: Registry version status is "
            f"{registered_version.status}, expected READY."
        )

    run_id = registered_version.run_id

    print("Model:", REGISTRY_MODEL_NAME)
    print("Version:", registered_version.version)
    print("Run ID:", run_id)

    # -------------------------------------------------
    # 3.2 Check validation status
    # -------------------------------------------------

    if registered_version.tags.get("validation_status") != "PASSED":
        raise RuntimeError(
            "Promotion refused: model validation status is not PASSED."
        )

    run = client.get_run(run_id)

    if run.data.tags.get("promotion_decision") != "PASSED":
        raise RuntimeError(
            "Promotion refused: MLflow run is not marked PASSED."
        )

    # Only promote the version currently assigned
    # to the candidate alias.
    candidate_alias = client.get_model_version_by_alias(
        REGISTRY_MODEL_NAME,
        "candidate",
    )

    if str(candidate_alias.version) != str(version):
        raise RuntimeError(
            f"Promotion refused: candidate alias points to "
            f"version {candidate_alias.version}, not version {version}."
        )

    # -------------------------------------------------
    # 3.3 Check metrics against configured thresholds
    # -------------------------------------------------

    config = load_config()

    evaluation_config = config["evaluation"]

    metrics = run.data.metrics

    accuracy = metrics.get("accuracy")
    f1_score = metrics.get("f1_score")

    if accuracy is None or f1_score is None:
        raise RuntimeError(
            "Promotion refused: required metrics are missing."
        )

    if accuracy < evaluation_config["minimum_accuracy"]:
        raise RuntimeError(
            "Promotion refused: accuracy is below the minimum threshold."
        )

    if f1_score < evaluation_config["minimum_f1_score"]:
        raise RuntimeError(
            "Promotion refused: F1-score is below the minimum threshold."
        )

    print("\nValidation checks:")
    print("Accuracy:", accuracy)
    print("F1-score:", f1_score)
    print("Validation: PASSED")

    # -------------------------------------------------
    # 3.4 Load candidate metadata
    # -------------------------------------------------

    candidate_metadata_path = (
        CANDIDATE_DIR / f"{run_id}.json"
    )

    if not candidate_metadata_path.exists():
        raise FileNotFoundError(
            f"Candidate metadata not found: {candidate_metadata_path}"
        )

    with open(candidate_metadata_path, "r", encoding="utf-8") as file:
        candidate_metadata = json.load(file)

    if candidate_metadata.get("run_id") != run_id:
        raise RuntimeError(
            "Candidate metadata run ID does not match Registry version."
        )

    # Recover sample counts from the original MLflow run parameters.
    candidate_metrics = candidate_metadata.get("metrics", {})

    for parameter in ("train_samples", "test_samples"):
        value = run.data.params.get(parameter)

        if value is not None:
            candidate_metrics[parameter] = int(value)

    # -------------------------------------------------
    # 3.5 Load model from MLflow Registry
    # -------------------------------------------------

    print("\nLoading model from MLflow Registry...")

    model_uri = (
        f"models:/{REGISTRY_MODEL_NAME}/{version}"
    )

    candidate_model = mlflow.sklearn.load_model(model_uri)

    if not hasattr(candidate_model, "predict"):
        raise RuntimeError(
            "Loaded model does not expose a predict method."
        )

    # Basic inference smoke test
    test_samples = [
        "This movie was excellent and very enjoyable.",
        "This movie was disappointing and boring.",
    ]

    predictions = candidate_model.predict(test_samples)

    if len(predictions) != len(test_samples):
        raise RuntimeError(
            "Model smoke test failed."
        )

    print("Model loaded successfully.")
    print("Smoke-test predictions:", predictions)

    # -------------------------------------------------
    # 3.6 Prepare production metadata
    # -------------------------------------------------

    production_metadata = {
        "model_name": candidate_metadata.get(
            "model_name",
            "SentimentOps Logistic Regression",
        ),
        "model_version": str(version),
        "algorithm": candidate_metadata.get(
            "algorithm",
            "TF-IDF + Logistic Regression",
        ),
        "dataset": candidate_metadata.get(
            "dataset",
            "stanfordnlp/imdb",
        ),
        "created_at": candidate_metadata.get("created_at"),
        "metrics": candidate_metrics,
        "registry": {
            "name": REGISTRY_MODEL_NAME,
            "version": str(version),
            "run_id": run_id,
            "alias": "production",
        },
    }

    # -------------------------------------------------
    # 3.7 Dry-run mode
    # -------------------------------------------------

    if not confirm:

        print("\n====================================")
        print("DRY RUN: PROMOTION NOT EXECUTED")
        print("====================================")

        print("Candidate version:", version)
        print("Would replace:", MODEL_PATH)
        print("Would update:", METADATA_PATH)
        print("Would assign alias: production")

        print("\nNo production files were modified.")
        print("Run again with --confirm to execute promotion.")

        return

    # -------------------------------------------------
    # 3.8 Check current production files
    # -------------------------------------------------

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Current production model not found: {MODEL_PATH}"
        )

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Current production metadata not found: {METADATA_PATH}"
        )

    # -------------------------------------------------
    # 3.9 Prepare temporary files and backups
    # -------------------------------------------------

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    backup_path = BACKUP_DIR / timestamp

    backup_path.mkdir(parents=True, exist_ok=False)

    temporary_model_path = MODEL_PATH.with_name(
        f".{MODEL_PATH.stem}_{timestamp}.tmp.joblib"
    )

    temporary_metadata_path = METADATA_PATH.with_name(
        f".{METADATA_PATH.name}_{timestamp}.tmp"
    )

    model_backup = backup_path / MODEL_PATH.name
    metadata_backup = backup_path / METADATA_PATH.name

    model_replaced = False
    metadata_replaced = False

    try:

        print("\nCreating production backup...")

        shutil.copy2(MODEL_PATH, model_backup)
        shutil.copy2(METADATA_PATH, metadata_backup)

        print("Backup directory:", backup_path)

        # Save the candidate to a temporary model file.
        joblib.dump(candidate_model, temporary_model_path)

        # Verify that the serialized model can be loaded.
        verified_model = joblib.load(temporary_model_path)

        verified_predictions = verified_model.predict(test_samples)

        if len(verified_predictions) != len(test_samples):
            raise RuntimeError(
                "Serialized model verification failed."
            )

        production_metadata["sha256"] = calculate_sha256(
            temporary_model_path
        )

        with open(
            temporary_metadata_path,
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(production_metadata, file, indent=4)

        # -------------------------------------------------
        # 3.10 Replace production files
        # -------------------------------------------------

        print("\nUpdating production artifacts...")

        os.replace(temporary_model_path, MODEL_PATH)
        model_replaced = True

        os.replace(temporary_metadata_path, METADATA_PATH)
        metadata_replaced = True

        # -------------------------------------------------
        # 3.11 Assign production alias
        # -------------------------------------------------

        print("\nAssigning production alias...")

        client.set_registered_model_alias(
            name=REGISTRY_MODEL_NAME,
            alias="production",
            version=str(version),
        )

        print("\n====================================")
        print("PROMOTION SUCCESSFUL")
        print("====================================")

        print("Production version:", version)
        print("Production alias: production")
        print("Model SHA-256:", production_metadata["sha256"])
        print("Backup:", backup_path)

        print("\nProduction artifacts updated successfully.")

    except Exception:

        print("\nPROMOTION ERROR")

        if model_replaced or metadata_replaced:

            print("Restoring previous production artifacts...")

            shutil.copy2(model_backup, MODEL_PATH)
            shutil.copy2(metadata_backup, METADATA_PATH)

            print("Previous files restored.")

        raise

    finally:

        if temporary_model_path.exists():
            temporary_model_path.unlink()

        if temporary_metadata_path.exists():
            temporary_metadata_path.unlink()


# =====================================================
# 4. COMMAND-LINE INTERFACE
# =====================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Controlled SentimentOps model promotion."
    )

    parser.add_argument(
        "--version",
        required=True,
        help="MLflow Registry version to promote.",
    )

    parser.add_argument(
        "--confirm",
        action="store_true",
        help="Execute the promotion. Without this option, run a dry-run.",
    )

    args = parser.parse_args()

    promote_model(
        version=args.version,
        confirm=args.confirm,
    )
