
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler

# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "TSLA_preprocessed.csv"
OUTPUT_DIR = BASE_DIR / "data" / "sequences"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LOOKBACK = 60
HORIZONS = [1, 5, 10]

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
df = df.sort_values("Date").reset_index(drop=True)

# Use Close as the prediction target.
values = df[["Close"]].values

# --------------------------------------------------
# 3. CHRONOLOGICAL SPLIT
# --------------------------------------------------

n = len(values)

train_end = int(n * 0.70)
val_end = int(n * 0.85)

print("=" * 60)
print("TESLA TIME SERIES DATA PREPARATION")
print("=" * 60)

print("\nTotal observations:", n)
print("Training observations:", train_end)
print("Validation observations:", val_end - train_end)
print("Testing observations:", n - val_end)

# --------------------------------------------------
# 4. SCALE WITHOUT DATA LEAKAGE
# --------------------------------------------------

scaler = MinMaxScaler(feature_range=(0, 1))

# Fit scaler ONLY on training observations.
scaler.fit(values[:train_end])

scaled_values = scaler.transform(values)

# --------------------------------------------------
# 5. CREATE SEQUENCES
# --------------------------------------------------

def create_sequences(data, target_start, target_end, horizon):

    X = []
    y = []

    for target_index in range(target_start, target_end):

        input_end = target_index - horizon + 1
        input_start = input_end - LOOKBACK

        if input_start < 0:
            continue

        X.append(data[input_start:input_end])
        y.append(data[target_index])

    return np.array(X), np.array(y)

# --------------------------------------------------
# 6. CREATE DATA FOR EACH FORECAST HORIZON
# --------------------------------------------------

for horizon in HORIZONS:

    # Training targets must remain within training period.
    X_train, y_train = create_sequences(
        scaled_values,
        LOOKBACK + horizon - 1,
        train_end,
        horizon
    )

    # Validation targets must remain within validation period.
    X_val, y_val = create_sequences(
        scaled_values,
        train_end,
        val_end,
        horizon
    )

    # Testing targets must remain within testing period.
    X_test, y_test = create_sequences(
        scaled_values,
        val_end,
        n,
        horizon
    )

    # Save arrays.
    np.savez_compressed(
        OUTPUT_DIR / f"horizon_{horizon}.npz",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test
    )

    print(f"\n{horizon}-DAY FORECAST")
    print("X_train:", X_train.shape, "y_train:", y_train.shape)
    print("X_val:  ", X_val.shape, "y_val:  ", y_val.shape)
    print("X_test: ", X_test.shape, "y_test: ", y_test.shape)

# --------------------------------------------------
# 7. SAVE SCALER AND SPLIT INFORMATION
# --------------------------------------------------

import joblib

joblib.dump(scaler, BASE_DIR / "models" / "price_scaler.pkl")

split_info = {
    "total_observations": n,
    "train_end": train_end,
    "validation_end": val_end,
    "lookback": LOOKBACK,
    "forecast_horizons": HORIZONS
}

pd.Series(split_info).to_json(
    OUTPUT_DIR / "split_information.json",
    indent=4
)

print("\nScaler saved successfully.")
print("Sequence datasets saved successfully.")
print("\nDATA PREPARATION COMPLETED!")

