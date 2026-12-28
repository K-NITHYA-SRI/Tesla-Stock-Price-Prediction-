
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score
)
from tensorflow.keras.models import load_model
import joblib

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data" / "sequences"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = [1, 5, 10]
MODEL_TYPES = ["SimpleRNN", "LSTM"]

# --------------------------------------------------
# 2. LOAD SCALER
# --------------------------------------------------

scaler = joblib.load(MODEL_DIR / "price_scaler.pkl")

results = []
prediction_files = []

# --------------------------------------------------
# 3. EVALUATE EACH MODEL
# --------------------------------------------------

for horizon in HORIZONS:

    dataset = np.load(DATA_DIR / f"horizon_{horizon}.npz")

    X_test = dataset["X_test"]
    y_test = dataset["y_test"]

    # Convert actual scaled values back to dollars.
    actual = scaler.inverse_transform(y_test).flatten()

    print("\n" + "=" * 60)
    print(f"{horizon}-DAY FORECAST EVALUATION")
    print("=" * 60)

    # Persistence baseline:
    # Predict the latest available Close in each input sequence.
    baseline_scaled = X_test[:, -1, 0].reshape(-1, 1)
    baseline = scaler.inverse_transform(baseline_scaled).flatten()

    baseline_mae = mean_absolute_error(actual, baseline)
    baseline_rmse = np.sqrt(mean_squared_error(actual, baseline))
    baseline_mape = mean_absolute_percentage_error(actual, baseline) * 100
    baseline_r2 = r2_score(actual, baseline)

    print("\nPersistence Baseline")
    print(f"MAE:  ${baseline_mae:.4f}")
    print(f"RMSE: ${baseline_rmse:.4f}")
    print(f"MAPE: {baseline_mape:.2f}%")
    print(f"R2:   {baseline_r2:.4f}")

    results.append({
        "Model": "Persistence",
        "Horizon": horizon,
        "MAE": baseline_mae,
        "RMSE": baseline_rmse,
        "MAPE": baseline_mape,
        "R2": baseline_r2
    })

    for model_type in MODEL_TYPES:

        model_path = MODEL_DIR / (
            f"{model_type.lower()}_{horizon}day.keras"
        )

        model = load_model(model_path)

        predicted_scaled = model.predict(
            X_test,
            verbose=0
        )

        predicted = scaler.inverse_transform(
            predicted_scaled
        ).flatten()

        mae = mean_absolute_error(actual, predicted)
        rmse = np.sqrt(mean_squared_error(actual, predicted))
        mape = mean_absolute_percentage_error(actual, predicted) * 100
        r2 = r2_score(actual, predicted)

        print(f"\n{model_type}")
        print(f"MAE:  ${mae:.4f}")
        print(f"RMSE: ${rmse:.4f}")
        print(f"MAPE: {mape:.2f}%")
        print(f"R2:   {r2:.4f}")

        results.append({
            "Model": model_type,
            "Horizon": horizon,
            "MAE": mae,
            "RMSE": rmse,
            "MAPE": mape,
            "R2": r2
        })

        # Save actual and predicted values.
        prediction_df = pd.DataFrame({
            "Actual_Close": actual,
            "Predicted_Close": predicted
        })

        prediction_path = REPORT_DIR / (
            f"{model_type.lower()}_{horizon}day_predictions.csv"
        )

        prediction_df.to_csv(prediction_path, index=False)
        prediction_files.append(prediction_path)

        # Plot actual vs predicted.
        plt.figure(figsize=(13, 6))

        plt.plot(
            actual,
            label="Actual Closing Price",
            linewidth=2
        )

        plt.plot(
            predicted,
            label=f"{model_type} Prediction",
            linewidth=1.5
        )

        plt.title(
            f"Tesla {model_type} - {horizon}-Day Forecast"
        )
        plt.xlabel("Test Observation")
        plt.ylabel("Closing Price (USD)")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        chart_path = FIGURE_DIR / (
            f"{model_type.lower()}_{horizon}day_prediction.png"
        )

        plt.savefig(chart_path, dpi=300)
        plt.close()

# --------------------------------------------------
# 4. SAVE FINAL COMPARISON
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_path = REPORT_DIR / "model_evaluation_results.csv"

results_df.to_csv(results_path, index=False)

print("\n" + "=" * 60)
print("FINAL MODEL COMPARISON")
print("=" * 60)

print(
    results_df.round(4).to_string(index=False)
)

print("\nResults saved to:", results_path)
print("\nEVALUATION COMPLETED SUCCESSFULLY!")
