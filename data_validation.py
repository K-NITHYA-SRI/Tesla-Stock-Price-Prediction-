
import pandas as pd
import numpy as np
from pathlib import Path

print("=" * 65)
print("       TESLA STOCK PRICE PREDICTION - DATA VALIDATION")
print("=" * 65)

# 1. Load dataset
file_path = Path("data/TSLA.csv")

if not file_path.exists():
    raise FileNotFoundError(f"Dataset not found: {file_path}")

df = pd.read_csv(file_path)

# 2. Convert Date into datetime
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

# 3. Sort records chronologically
df = df.sort_values("Date").reset_index(drop=True)

# 4. Dataset information
print("\n1. DATASET INFORMATION")
print("-" * 45)
print("Shape:", df.shape)
print("Date range:", df["Date"].min(), "to", df["Date"].max())
print("Columns:", df.columns.tolist())

# 5. Missing values
print("\n2. MISSING VALUES")
print("-" * 45)
print(df.isnull().sum())

# 6. Duplicate checks
print("\n3. DUPLICATE CHECK")
print("-" * 45)
print("Duplicate rows:", df.duplicated().sum())
print("Duplicate dates:", df["Date"].duplicated().sum())

# 7. Data types
print("\n4. DATA TYPES")
print("-" * 45)
print(df.dtypes)

# 8. Numerical summary
print("\n5. STATISTICAL SUMMARY")
print("-" * 45)
print(df.describe().round(2))

# 9. Validate stock prices
print("\n6. PRICE VALIDATION")
print("-" * 45)

price_columns = ["Open", "High", "Low", "Close", "Adj Close"]

print("Non-positive prices:")
print((df[price_columns] <= 0).sum())

print("High below Low:", (df["High"] < df["Low"]).sum())
print("High below Open:", (df["High"] < df["Open"]).sum())
print("High below Close:", (df["High"] < df["Close"]).sum())
print("Low above Open:", (df["Low"] > df["Open"]).sum())
print("Low above Close:", (df["Low"] > df["Close"]).sum())
print("Negative volume:", (df["Volume"] < 0).sum())

# 10. Target variable
print("\n7. TARGET VARIABLE")
print("-" * 45)
print("Prediction target: Close")
print("Closing price range:")
print("Minimum:", df["Close"].min())
print("Maximum:", df["Close"].max())
print("Average:", round(df["Close"].mean(), 2))

# 11. Final validation status
print("\n8. FINAL STATUS")
print("-" * 45)

if df.isnull().sum().sum() == 0 and df["Date"].notna().all():
    print("Basic missing-value and date checks passed.")
else:
    print("Data quality issues require investigation.")

print("\nDataset validation completed.")
print("=" * 65)
