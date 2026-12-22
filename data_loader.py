
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parents[1]

LABELS = ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]


def load_fever_data():

    train_path = BASE_DIR / "data" / "train.jsonl"
    dev_path = BASE_DIR / "data" / "dev.jsonl"

    if not train_path.exists() or not dev_path.exists():
        raise FileNotFoundError(
            "FEVER train.jsonl or dev.jsonl not found in data folder."
        )

    print("\nLoading original FEVER dataset...")

    train_df = pd.read_json(train_path, lines=True)
    test_df = pd.read_json(dev_path, lines=True)

    train_df = train_df[["id", "claim", "label"]].dropna()
    test_df = test_df[["id", "claim", "label"]].dropna()

    train_df = train_df.drop_duplicates(subset="id")
    test_df = test_df.drop_duplicates(subset="id")

    train_df = train_df[train_df["label"].isin(LABELS)]
    test_df = test_df[test_df["label"].isin(LABELS)]

    if set(train_df["label"].unique()) != set(LABELS):
        raise ValueError("Training dataset must contain all three labels.")

    if set(test_df["label"].unique()) != set(LABELS):
        raise ValueError("Development dataset must contain all three labels.")

    print("\nTraining label distribution:")
    print(train_df["label"].value_counts())

    print("\nTesting label distribution:")
    print(test_df["label"].value_counts())

    train_df, _ = train_test_split(
        train_df,
        train_size=20000,
        stratify=train_df["label"],
        random_state=42
    )

    X_train = train_df["claim"]
    y_train = train_df["label"]

    X_test = test_df["claim"]
    y_test = test_df["label"]

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))
    print("Classes:", sorted(y_train.unique()))

    return X_train, X_test, y_train, y_test
