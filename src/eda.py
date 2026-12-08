"""Small reproducible exploratory data analysis script."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "healthcare_patients.csv")
print("\n--- Shape ---")
print(df.shape)
print("\n--- Data types ---")
print(df.dtypes)
print("\n--- Missing values ---")
print(df.isna().sum())
print("\n--- Descriptive statistics ---")
print(df.describe().round(2))
print("\n--- Outcome counts ---")
print(df["diabetes_outcome"].value_counts())
print("\n--- Average values by outcome ---")
print(df.groupby("diabetes_outcome")[["glucose","bmi","age"]].mean().round(2))
