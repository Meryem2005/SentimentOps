
import time
import joblib
import psutil
import os
import json
from pathlib import Path

MODEL_PATH = Path("ml/artifacts/sentiment_model.joblib")

print("Loading trained model...")
model = joblib.load(MODEL_PATH)

process = psutil.Process(os.getpid())

# Example reviews
reviews = [
    "This movie was absolutely wonderful and amazing!",
    "The film was boring and a complete waste of time.",
    "The acting was excellent and the story was beautiful.",
    "I hated this movie. It was disappointing."
]

# Warm-up: initialize internal operations
model.predict(reviews[:1])

# Measure memory before inference
memory_before = process.memory_info().rss / (1024 * 1024)

# Measure inference time
start = time.perf_counter()

predictions = model.predict(reviews)

inference_duration = time.perf_counter() - start

# Measure memory after inference
memory_after = process.memory_info().rss / (1024 * 1024)

print("\nInference results:")
for review, prediction in zip(reviews, predictions):
    sentiment = "Positive" if prediction == 1 else "Negative"
    print(f"{sentiment}: {review}")

results = {
    "number_of_reviews": len(reviews),
    "total_inference_seconds": round(inference_duration, 6),
    "average_inference_ms": round(
        inference_duration / len(reviews) * 1000, 4
    ),
    "process_memory_before_mb": round(memory_before, 2),
    "process_memory_after_mb": round(memory_after, 2),
    "process_memory_change_mb": round(
        memory_after - memory_before, 2
    )
}

print("\nBenchmark metrics:")
print(json.dumps(results, indent=4))

output_path = Path("ml/evaluation/benchmark.json")
output_path.write_text(json.dumps(results, indent=4), encoding="utf-8")

print("\nBenchmark saved:", output_path)
