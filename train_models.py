
import os
import random
import numpy as np
import tensorflow as tf
from pathlib import Path
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, SimpleRNN, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

# --------------------------------------------------
# 1. REPRODUCIBILITY
# --------------------------------------------------

SEED = 42

os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# --------------------------------------------------
# 2. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data" / "sequences"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = [1, 5, 10]
EPOCHS = 100
BATCH_SIZE = 32

# --------------------------------------------------
# 3. MODEL BUILDER
# --------------------------------------------------

def build_model(model_type):

    model = Sequential()

    model.add(Input(shape=(60, 1)))

    if model_type == "SimpleRNN":
        model.add(SimpleRNN(64, activation="tanh"))

    elif model_type == "LSTM":
        model.add(LSTM(64, activation="tanh"))

    model.add(Dropout(0.2))
    model.add(Dense(32, activation="relu"))
    model.add(Dense(1))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="mse",
        metrics=["mae"]
    )

    return model

# --------------------------------------------------
# 4. TRAIN ALL SIX MODELS
# --------------------------------------------------

results = []

for horizon in HORIZONS:

    print("\n" + "=" * 60)
    print(f"FORECAST HORIZON: {horizon} DAY(S)")
    print("=" * 60)

    dataset = np.load(DATA_DIR / f"horizon_{horizon}.npz")

    X_train = dataset["X_train"]
    y_train = dataset["y_train"]

    X_val = dataset["X_val"]
    y_val = dataset["y_val"]

    for model_type in ["SimpleRNN", "LSTM"]:

        print(f"\nTraining {model_type} for {horizon}-day forecast...")

        model = build_model(model_type)

        model_path = MODEL_DIR / f"{model_type.lower()}_{horizon}day.keras"

        callbacks = [
            EarlyStopping(
                monitor="val_loss",
                patience=12,
                restore_best_weights=True
            ),

            ModelCheckpoint(
                filepath=str(model_path),
                monitor="val_loss",
                save_best_only=True
            ),

            ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=5,
                min_lr=0.00001
            )
        ]

        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=callbacks,
            shuffle=False,
            verbose=1
        )

        best_epoch = int(np.argmin(history.history["val_loss"]) + 1)
        best_val_loss = float(min(history.history["val_loss"]))

        results.append({
            "Model": model_type,
            "Forecast_Horizon": horizon,
            "Best_Epoch": best_epoch,
            "Best_Validation_MSE": best_val_loss
        })

        print(f"\nBest epoch: {best_epoch}")
        print(f"Best validation MSE: {best_val_loss:.6f}")
        print(f"Saved model: {model_path}")

# --------------------------------------------------
# 5. SAVE TRAINING SUMMARY
# --------------------------------------------------

import pandas as pd

results_df = pd.DataFrame(results)

summary_path = BASE_DIR / "reports" / "training_summary.csv"

results_df.to_csv(summary_path, index=False)

print("\n" + "=" * 60)
print("ALL MODEL TRAINING COMPLETED!")
print("=" * 60)

print(results_df.to_string(index=False))
print("\nTraining summary saved to:", summary_path)
