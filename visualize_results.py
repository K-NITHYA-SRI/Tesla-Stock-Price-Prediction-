
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
REPORT_DIR = BASE_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")

print("=" * 60)
print("TESLA MODEL RESULTS VISUALIZATION")
print("=" * 60)


# --------------------------------------------------
# 2. LOAD PREDICTIONS
# --------------------------------------------------

models = ["simplernn", "lstm"]

prediction_files = {
    "SimpleRNN": "simplernn_1day_predictions.csv",
    "LSTM": "lstm_1day_predictions.csv",
    "Tuned LSTM": "tuned_lstm_1day_predictions.csv"
}

predictions = {}

for model_name, filename in prediction_files.items():

    path = REPORT_DIR / filename

    if not path.exists():
        print(f"Missing prediction file: {filename}")
        continue

    predictions[model_name] = pd.read_csv(path)

# --------------------------------------------------
# 3. ACTUAL VS PREDICTED
# --------------------------------------------------

plt.figure(figsize=(14, 7))

for model_name, df in predictions.items():

    plt.plot(
        df["Predicted_Close"].values,
        label=f"{model_name} Prediction",
        linewidth=1.5
    )

actual = next(iter(predictions.values()))["Actual_Close"]

plt.plot(
    actual.values,
    label="Actual Closing Price",
    linewidth=2,
    linestyle="--"
)

plt.title(
    "Tesla Stock: Actual vs Predicted Closing Prices",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel("Test Observation")
plt.ylabel("Closing Price (USD)")
plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "07_actual_vs_predicted.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 4. PREDICTION ERROR DISTRIBUTION
# --------------------------------------------------

plt.figure(figsize=(12, 7))

for model_name, df in predictions.items():

    errors = (
        df["Actual_Close"] - df["Predicted_Close"]
    )

    sns.kdeplot(
        errors,
        label=model_name,
        fill=False
    )

plt.axvline(0, linestyle="--")

plt.title(
    "Distribution of Prediction Errors",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel("Prediction Error (USD)")
plt.ylabel("Density")
plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "08_prediction_error_distribution.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 5. TRAINING AND VALIDATION LOSS
# --------------------------------------------------

history_path = REPORT_DIR / "tuned_lstm_training_history.csv"

if history_path.exists():

    history = pd.read_csv(history_path)

    plt.figure(figsize=(12, 6))

    plt.plot(
        history["loss"],
        label="Training Loss"
    )

    plt.plot(
        history["val_loss"],
        label="Validation Loss"
    )

    plt.title(
        "Tuned LSTM Training and Validation Loss",
        fontsize=16,
        fontweight="bold"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Mean Squared Error")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "09_tuned_lstm_learning_curve.png",
        dpi=300
    )

    plt.close()


# --------------------------------------------------
# 6. MODEL METRIC COMPARISON
# --------------------------------------------------

evaluation_path = REPORT_DIR / "model_evaluation_results.csv"
tuned_path = REPORT_DIR / "tuned_lstm_evaluation.csv"

if evaluation_path.exists() and tuned_path.exists():

    original = pd.read_csv(evaluation_path)
    tuned = pd.read_csv(tuned_path)

    combined = pd.concat(
        [original, tuned],
        ignore_index=True
    )

    combined = combined[
        combined["Horizon"] == 1
    ]

    combined.to_csv(
        REPORT_DIR / "final_1day_model_comparison.csv",
        index=False
    )

    metrics = ["MAE", "RMSE", "MAPE"]

    for metric in metrics:

        plt.figure(figsize=(10, 6))

        sns.barplot(
            data=combined,
            x="Model",
            y=metric
        )

        plt.title(
            f"1-Day Forecast Model Comparison: {metric}",
            fontsize=15,
            fontweight="bold"
        )

        plt.xticks(rotation=15)
        plt.tight_layout()

        plt.savefig(
            FIGURE_DIR / f"10_model_comparison_{metric.lower()}.png",
            dpi=300
        )

        plt.close()


# --------------------------------------------------
# 7. PRINT GENERATED FILES
# --------------------------------------------------

print("\nVisualization completed!")

print("\nGenerated figures:")

for file in sorted(FIGURE_DIR.glob("*.png")):
    if file.name.startswith(("07_", "08_", "09_", "10_")):
        print(file.name)

print("\nAll visualizations saved successfully!")
