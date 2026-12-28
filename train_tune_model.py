
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
import numpy as np
import pandas as pd
import tensorflow as tf

from pathlib import Path
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dropout, Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
SEQUENCE_DIR = DATA_DIR / "sequences"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

print("=" * 60)
print("TESLA TUNED LSTM MODEL TRAINING")
print("=" * 60)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

train_data = np.load(SEQUENCE_DIR / "horizon_1.npz")

X_train = train_data["X_train"].astype(np.float32)
y_train = train_data["y_train"].astype(np.float32)

X_val = train_data["X_val"].astype(np.float32)
y_val = train_data["y_val"].astype(np.float32)

X_test = train_data["X_test"].astype(np.float32)
y_test = train_data["y_test"].astype(np.float32)

scaler_path = MODEL_DIR / "price_scaler.pkl"

import joblib
scaler = joblib.load(scaler_path)

print("\nTraining:", X_train.shape, y_train.shape)
print("Validation:", X_val.shape, y_val.shape)
print("Testing:", X_test.shape, y_test.shape)

# --------------------------------------------------
# 3. LOAD BEST HYPERPARAMETERS
# --------------------------------------------------

with open(REPORT_DIR / "best_hyperparameters.json") as f:
    tuning_results = json.load(f)

best_params = tuning_results["best_parameters"]

units = int(best_params["units"])
dropout = float(best_params["dropout"])
learning_rate = float(best_params["learning_rate"])

print("\nSelected hyperparameters:")
print("Units:", units)
print("Dropout:", dropout)
print("Learning rate:", learning_rate)

# --------------------------------------------------
# 4. BUILD TUNED LSTM
# --------------------------------------------------

tf.keras.utils.set_random_seed(42)

model = Sequential([
    Input(shape=(X_train.shape[1], X_train.shape[2])),
    LSTM(units),
    Dropout(dropout),
    Dense(32, activation="relu"),
    Dense(1)
])

model.compile(
    optimizer=Adam(learning_rate=learning_rate),
    loss="mse",
    metrics=["mae"]
)

model.summary()

# --------------------------------------------------
# 5. CALLBACKS
# --------------------------------------------------

callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=12,
        restore_best_weights=True
    ),
    ModelCheckpoint(
        filepath=MODEL_DIR / "tuned_lstm_1day_best.keras",
        monitor="val_loss",
        save_best_only=True
    )
]

# --------------------------------------------------
# 6. TRAIN
# --------------------------------------------------

print("\nStarting tuned LSTM training...")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=32,
    shuffle=False,
    callbacks=callbacks,
    verbose=1
)

# --------------------------------------------------
# 7. SAVE FINAL MODEL
# --------------------------------------------------

model.save(MODEL_DIR / "tuned_lstm_1day.keras")

# --------------------------------------------------
# 8. TEST EVALUATION
# --------------------------------------------------

predictions_scaled = model.predict(X_test, verbose=0)

actual_prices = scaler.inverse_transform(
    y_test.reshape(-1, 1)
).ravel()

predicted_prices = scaler.inverse_transform(
    predictions_scaled.reshape(-1, 1)
).ravel()

mae = np.mean(np.abs(actual_prices - predicted_prices))

rmse = np.sqrt(
    np.mean((actual_prices - predicted_prices) ** 2)
)

mape = np.mean(
    np.abs(
        (actual_prices - predicted_prices) / actual_prices
    )
) * 100

ss_res = np.sum(
    (actual_prices - predicted_prices) ** 2
)

ss_tot = np.sum(
    (actual_prices - np.mean(actual_prices)) ** 2
)

r2 = 1 - (ss_res / ss_tot)

print("\n" + "=" * 60)
print("TUNED LSTM TEST RESULTS")
print("=" * 60)

print(f"MAE:  ${mae:.4f}")
print(f"RMSE: ${rmse:.4f}")
print(f"MAPE: {mape:.4f}%")
print(f"R2:   {r2:.4f}")

# --------------------------------------------------
# 9. SAVE METRICS
# --------------------------------------------------

metrics = pd.DataFrame([{
    "Model": "Tuned LSTM",
    "Horizon": 1,
    "MAE": mae,
    "RMSE": rmse,
    "MAPE": mape,
    "R2": r2
}])

metrics.to_csv(
    REPORT_DIR / "tuned_lstm_evaluation.csv",
    index=False
)

# --------------------------------------------------
# 10. SAVE PREDICTIONS
# --------------------------------------------------

prediction_df = pd.DataFrame({
    "Actual_Close": actual_prices,
    "Predicted_Close": predicted_prices
})

prediction_df.to_csv(
    REPORT_DIR / "tuned_lstm_1day_predictions.csv",
    index=False
)

# --------------------------------------------------
# 11. SAVE TRAINING HISTORY
# --------------------------------------------------

history_df = pd.DataFrame(history.history)

history_df.to_csv(
    REPORT_DIR / "tuned_lstm_training_history.csv",
    index=False
)

print("\nSaved:")
print("models/tuned_lstm_1day.keras")
print("models/tuned_lstm_1day_best.keras")
print("reports/tuned_lstm_evaluation.csv")
print("reports/tuned_lstm_1day_predictions.csv")
print("reports/tuned_lstm_training_history.csv")

print("\nTUNED LSTM TRAINING COMPLETED!")
