
import pandas as pd
import numpy as np
from pathlib import Path

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "TSLA.csv"
OUTPUT_PATH = BASE_DIR / "data" / "TSLA_preprocessed.csv"

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("=" * 60)
print("TESLA STOCK DATA PREPROCESSING")
print("=" * 60)

df = pd.read_csv(DATA_PATH)

print("\nOriginal dataset shape:", df.shape)

# --------------------------------------------------
# 3. DATE CONVERSION AND SORTING
# --------------------------------------------------

df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

df = df.dropna(subset=["Date"])
df = df.sort_values("Date").reset_index(drop=True)

# --------------------------------------------------
# 4. NUMERIC CONVERSION
# --------------------------------------------------

numeric_columns = [
    "Open", "High", "Low", "Close", "Adj Close", "Volume"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# --------------------------------------------------
# 5. MISSING VALUE HANDLING
# --------------------------------------------------

print("\nMissing values before handling:")
print(df.isnull().sum())

# Time-aware interpolation for numeric columns.
# Limit direction to avoid filling from future values
# backwards into earlier observations.
df[numeric_columns] = df[numeric_columns].ffill()

# Remove rows still containing missing values.
df = df.dropna(subset=numeric_columns).reset_index(drop=True)

# --------------------------------------------------
# 6. DUPLICATE CHECK
# --------------------------------------------------

df = df.drop_duplicates(subset=["Date"], keep="last")
df = df.sort_values("Date").reset_index(drop=True)

# --------------------------------------------------
# 7. FEATURE ENGINEERING
# --------------------------------------------------

df["Daily_Return"] = df["Close"].pct_change()

df["MA_7"] = df["Close"].rolling(window=7).mean()
df["MA_30"] = df["Close"].rolling(window=30).mean()

df["Volatility_7"] = df["Daily_Return"].rolling(window=7).std()

# Remove rows created by rolling-window calculations.
df = df.dropna().reset_index(drop=True)

# --------------------------------------------------
# 8. FINAL VALIDATION
# --------------------------------------------------

print("\nFinal dataset shape:", df.shape)
print("Date range:", df["Date"].min(), "to", df["Date"].max())

print("\nFinal missing values:")
print(df.isnull().sum())

print("\nFirst five rows:")
print(df.head())

print("\nFinal dataset saved to:")
df.to_csv(OUTPUT_PATH, index=False)
print(OUTPUT_PATH)

print("\nPREPROCESSING COMPLETED SUCCESSFULLY!")
