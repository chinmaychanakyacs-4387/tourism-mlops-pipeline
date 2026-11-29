"""
Stage 1 - Data Registration
---------------------------
Validates the raw dataset in data/ against the expected schema, prints a
summary and writes a registration record (data/registry.json).

If validation fails, the script exits with code 1. GitHub Actions treats
that as a failed step, so the pipeline stops before bad data is used.
"""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

DATA_PATH = Path("data/tourism.csv")
REGISTRY_PATH = Path("data/registry.json")
TARGET = "ProdTaken"

# Expected schema: column name -> broad type ("num" = numeric, "cat" = text)
EXPECTED_COLUMNS = {
    "CustomerID": "num", "ProdTaken": "num", "Age": "num",
    "TypeofContact": "cat", "CityTier": "num", "DurationOfPitch": "num",
    "Occupation": "cat", "Gender": "cat", "NumberOfPersonVisiting": "num",
    "NumberOfFollowups": "num", "ProductPitched": "cat",
    "PreferredPropertyStar": "num", "MaritalStatus": "cat",
    "NumberOfTrips": "num", "Passport": "num",
    "PitchSatisfactionScore": "num", "OwnCar": "num",
    "NumberOfChildrenVisiting": "num", "Designation": "cat",
    "MonthlyIncome": "num",
}


def file_sha256(path: Path) -> str:
    """Fingerprint of the file, so we can tell later exactly which data version was used."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(df: pd.DataFrame) -> list:
    """Return a list of problems found. An empty list means the data passed."""
    problems = []

    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        problems.append(f"Missing expected columns: {missing}")

    for col, kind in EXPECTED_COLUMNS.items():
        if col in df.columns and kind == "num" and not pd.api.types.is_numeric_dtype(df[col]):
            problems.append(f"Column '{col}' should be numeric but is {df[col].dtype}")

    if TARGET in df.columns and not set(df[TARGET].dropna().unique()) <= {0, 1}:
        problems.append(f"Target '{TARGET}' must contain only 0 and 1")

    if len(df) == 0:
        problems.append("Dataset is empty")

    return problems


def main():
    if not DATA_PATH.exists():
        sys.exit(f"ERROR: dataset not found at {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]

    print("=" * 60)
    print("DATA REGISTRATION SUMMARY")
    print("=" * 60)
    print(f"File            : {DATA_PATH}")
    print(f"Rows x Columns  : {df.shape[0]} x {df.shape[1]}")
    print(f"Extra columns   : {extra if extra else 'None'} (will be dropped in preparation)")
    print(f"Missing values  : {int(df.isna().sum().sum())}")
    print(f"Duplicate rows  : {int(df.duplicated().sum())}")
    print("\nTarget distribution (ProdTaken):")
    print(df[TARGET].value_counts().rename({0: "0 - Not purchased", 1: "1 - Purchased"}).to_string())
    print("\nNumeric summary:")
    print(df.describe().T[["mean", "min", "max"]].round(2).to_string())

    problems = validate(df)
    if problems:
        print("\nVALIDATION FAILED:")
        for p in problems:
            print(f"  - {p}")
        sys.exit(1)

    record = {
        "dataset": DATA_PATH.name,
        "registered_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sha256": file_sha256(DATA_PATH),
        "rows": int(df.shape[0]),
        "columns": list(df.columns),
        "target": TARGET,
        "positive_rate": round(float(df[TARGET].mean()), 4),
    }
    REGISTRY_PATH.write_text(json.dumps(record, indent=2))
    print(f"\nVALIDATION PASSED - all {len(EXPECTED_COLUMNS)} expected columns present.")
    print(f"Dataset registered in {REGISTRY_PATH}")


if __name__ == "__main__":
    main()
