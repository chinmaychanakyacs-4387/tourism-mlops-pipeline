"""
Stage 2 - Data Preparation
--------------------------
Loads the registered dataset from the repository's data/ folder, cleans it,
removes columns that should not be used for modelling, and saves a
stratified train/test split to data/processed/.

In GitHub Actions, data/processed/ is uploaded as a workflow artifact so the
training job can download exactly these splits.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/tourism.csv")
OUT_DIR = Path("data/processed")
TARGET = "ProdTaken"
TEST_SIZE = 0.30
RANDOM_STATE = 42

# Columns removed before modelling, with the reason for each
DROP_COLUMNS = {
    "Unnamed: 0": "leftover row index from an earlier export - no meaning",
    "CustomerID": "unique identifier - carries no predictive signal",
    "Designation": "maps one-to-one onto ProductPitched - redundant duplicate information",
}


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 1. Drop unnecessary columns (only those actually present)
    to_drop = [c for c in DROP_COLUMNS if c in df.columns]
    df = df.drop(columns=to_drop)
    for c in to_drop:
        print(f"Dropped '{c}': {DROP_COLUMNS[c]}")

    # 2. Fix the data-entry typo in Gender ("Fe Male" -> "Female")
    n_typo = int((df["Gender"] == "Fe Male").sum())
    df["Gender"] = df["Gender"].replace("Fe Male", "Female")
    print(f"Fixed {n_typo} 'Fe Male' entries in Gender")

    # 3. Remove repeated customers (identical on every attribute once IDs are gone),
    #    so the same customer cannot appear in both train and test
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Removed {before - len(df)} duplicate customer records")

    # 4. Safety net: drop any rows with a missing target, fill other gaps
    df = df.dropna(subset=[TARGET])
    for col in df.columns:
        if df[col].isna().any():
            fill = df[col].median() if pd.api.types.is_numeric_dtype(df[col]) else df[col].mode()[0]
            df[col] = df[col].fillna(fill)
            print(f"Filled missing values in '{col}'")

    return df


def main():
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {DATA_PATH}: {df.shape}")

    df = clean(df)
    print(f"Cleaned dataset: {df.shape}")

    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    # Stratify so both splits keep the same ~19% purchase rate
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat([X_train, y_train], axis=1).to_csv(OUT_DIR / "train.csv", index=False)
    pd.concat([X_test, y_test], axis=1).to_csv(OUT_DIR / "test.csv", index=False)

    print(f"Train: {X_train.shape[0]} rows | purchase rate {y_train.mean():.3f}")
    print(f"Test : {X_test.shape[0]} rows | purchase rate {y_test.mean():.3f}")
    print(f"Saved splits to {OUT_DIR}/")


if __name__ == "__main__":
    main()
