
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Create output directory
output_dir = Path("reports/figures")
output_dir.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv("data/TSLA.csv")

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

# Feature engineering for EDA
df["Daily_Return"] = df["Close"].pct_change() * 100
df["MA_30"] = df["Close"].rolling(window=30).mean()
df["MA_100"] = df["Close"].rolling(window=100).mean()

sns.set_theme(style="whitegrid")

print("=" * 60)
print("       TESLA STOCK PRICE - EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# 1. Closing Price Trend
plt.figure(figsize=(14, 6))
plt.plot(df["Date"], df["Close"], linewidth=1.2)
plt.title("Tesla Historical Closing Price")
plt.xlabel("Date")
plt.ylabel("Closing Price (USD)")
plt.tight_layout()
plt.savefig(output_dir / "01_closing_price.png", dpi=300)
plt.show()
plt.close()

# 2. Trading Volume
plt.figure(figsize=(14, 6))
plt.plot(df["Date"], df["Volume"], linewidth=1)
plt.title("Tesla Historical Trading Volume")
plt.xlabel("Date")
plt.ylabel("Trading Volume")
plt.tight_layout()
plt.savefig(output_dir / "02_trading_volume.png", dpi=300)
plt.show()
plt.close()

# 3. Moving Averages
plt.figure(figsize=(14, 6))
plt.plot(df["Date"], df["Close"], label="Closing Price", alpha=0.6)
plt.plot(df["Date"], df["MA_30"], label="30-Day Moving Average")
plt.plot(df["Date"], df["MA_100"], label="100-Day Moving Average")
plt.title("Tesla Closing Price with Moving Averages")
plt.xlabel("Date")
plt.ylabel("Price (USD)")
plt.legend()
plt.tight_layout()
plt.savefig(output_dir / "03_moving_averages.png", dpi=300)
plt.show()
plt.close()

# 4. Daily Returns Distribution
plt.figure(figsize=(10, 6))
sns.histplot(df["Daily_Return"].dropna(), bins=50, kde=True)
plt.title("Distribution of Tesla Daily Returns")
plt.xlabel("Daily Return (%)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(output_dir / "04_daily_returns.png", dpi=300)
plt.show()
plt.close()

# 5. Correlation Heatmap
numerical_columns = [
    "Open", "High", "Low", "Close", "Adj Close", "Volume"
]

plt.figure(figsize=(10, 7))
sns.heatmap(
    df[numerical_columns].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Tesla Stock Feature Correlation")
plt.tight_layout()
plt.savefig(output_dir / "05_correlation_heatmap.png", dpi=300)
plt.show()
plt.close()

# Summary
print("\nEDA SUMMARY")
print("-" * 50)
print("Average closing price:", round(df["Close"].mean(), 2))
print("Maximum closing price:", round(df["Close"].max(), 2))
print("Minimum closing price:", round(df["Close"].min(), 2))
print("Average trading volume:", round(df["Volume"].mean(), 2))
print("Average daily return (%):", round(df["Daily_Return"].mean(), 4))
print("Daily return volatility (%):", round(df["Daily_Return"].std(), 4))

print("\nAll five charts saved successfully!")
print("Location:", output_dir.resolve())
