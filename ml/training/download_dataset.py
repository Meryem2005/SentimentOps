from datasets import load_dataset
import pandas as pd
from pathlib import Path

print("Downloading IMDb dataset...")

dataset = load_dataset("stanfordnlp/imdb")

train_df = pd.DataFrame(dataset["train"])
test_df = pd.DataFrame(dataset["test"])

output_dir = Path("ml/data/raw")
output_dir.mkdir(parents=True, exist_ok=True)

train_df.to_csv(output_dir / "train.csv", index=False)
test_df.to_csv(output_dir / "test.csv", index=False)

print("\nDataset downloaded successfully!")
print(f"Training samples: {len(train_df)}")
print(f"Testing samples: {len(test_df)}")

print("\nTraining distribution:")
print(train_df["label"].value_counts())

print("\nTesting distribution:")
print(test_df["label"].value_counts())
