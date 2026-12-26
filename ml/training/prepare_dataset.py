
import pandas as pd
import re
from pathlib import Path

RAW_DIR = Path("ml/data/raw")
PROCESSED_DIR = Path("ml/data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def clean_text(text):
    """Normalize review text while preserving useful words."""
    text = str(text).lower()
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


for split in ["train", "test"]:
    df = pd.read_csv(RAW_DIR / f"{split}.csv")

    print(f"\nProcessing {split} dataset...")
    print("Initial rows:", len(df))

    df = df.dropna(subset=["text", "label"])
    df = df.drop_duplicates(subset=["text"])

    df["text"] = df["text"].apply(clean_text)
    df = df[df["text"].str.len() > 0]

    df["label"] = df["label"].astype(int)

    output_path = PROCESSED_DIR / f"{split}.csv"
    df.to_csv(output_path, index=False)

    print("Final rows:", len(df))
    print("Saved to:", output_path)

print("\nDataset preparation completed!")
