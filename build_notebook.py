
from pathlib import Path
import nbformat as nbf

notebook = nbf.v4.new_notebook()
notebook["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3"
    },
    "language_info": {"name": "python"}
}

cells = [
("markdown", """# Tesla Stock Price Prediction Using Deep Learning

**Project Domain:** Financial Services  
**Models:** SimpleRNN, LSTM and tuned LSTM  
**Forecast horizons:** 1, 5 and 10 trading days

## Project Overview
This project analyzes historical Tesla (TSLA) stock prices and evaluates recurrent neural network models for time-series forecasting.

### Objectives
- Inspect and validate historical stock data.
- Perform data cleaning and exploratory data analysis.
- Engineer time-series features.
- Prepare chronological training, validation and test datasets.
- Train SimpleRNN and LSTM models.
- Tune LSTM hyperparameters using GridSearchCV and TimeSeriesSplit.
- Compare models against a persistence baseline.

> **Data limitation:** The supplied dataset covers 29 June 2010 to 3 February 2020. This project uses historical data only. It does not provide live Tesla prices or verified future forecasts.

### Target variable
The primary prediction target is `Close` (closing price), not `Adj Close`."""),
("code", """from pathlib import Path
import sys
import json
import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

# Locate the project root whether the notebook is opened from
# the project folder or its notebooks subfolder.
ROOT = Path.cwd()
if not (ROOT / "data").exists() and (ROOT.parent / "data").exists():
    ROOT = ROOT.parent

DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

print("Project root:", ROOT)
print("Python:", sys.executable)
print("Dataset exists:", (DATA_DIR / "TSLA.csv").exists())

if not (DATA_DIR / "TSLA.csv").exists():
    raise FileNotFoundError("Place TSLA.csv inside the project's data folder.")

plt.rcParams["figure.figsize"] = (12, 5)
plt.rcParams["axes.grid"] = True"""),
("markdown", """## 1. Dataset Loading and Initial Inspection

The dataset contains daily historical Tesla stock information, including opening, highest, lowest, closing and adjusted closing prices, and trading volume."""),
("code", """df = pd.read_csv(DATA_DIR / "TSLA.csv")
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df = df.sort_values("Date").reset_index(drop=True)

print("Dataset shape:", df.shape)
print("\\nColumns:")
print(df.columns.tolist())
print("\\nFirst five rows:")
display(df.head())
print("\\nDataset information:")
df.info()
print("\\nDescriptive statistics:")
display(df.describe().T)"""),
("markdown", """## 2. Data Quality Validation

We inspect missing values, duplicate records, duplicate dates, invalid prices and trading-volume values before analysis."""),
("code", """print("Missing values:")
display(df.isnull().sum().to_frame("Missing count"))

print("Duplicate rows:", df.duplicated().sum())
print("Duplicate dates:", df["Date"].duplicated().sum())
print("Date range:", df["Date"].min(), "to", df["Date"].max())

price_columns = ["Open", "High", "Low", "Close", "Adj Close"]
print("Non-positive prices:")
display((df[price_columns] <= 0).sum().to_frame("Count"))

print("Negative volume:", (df["Volume"] < 0).sum())

assert df["Date"].notna().all(), "Invalid dates found."
assert df["Close"].notna().all(), "Missing closing prices found."
assert (df["Close"] > 0).all(), "Non-positive closing prices found."
assert not df["Date"].duplicated().any(), "Duplicate dates found."

print("Core validation checks passed.")"""),
("markdown", """## 3. Exploratory Data Analysis

We examine the closing-price trend, trading volume and daily returns to understand the historical behavior of Tesla stock."""),
("code", """fig, axes = plt.subplots(3, 1, figsize=(14, 13))

axes[0].plot(df["Date"], df["Close"])
axes[0].set_title("Tesla Historical Closing Price")
axes[0].set_ylabel("Price (USD)")

axes[1].plot(df["Date"], df["Volume"])
axes[1].set_title("Tesla Trading Volume")
axes[1].set_ylabel("Volume")

daily_returns = df["Close"].pct_change() * 100
axes[2].plot(df["Date"], daily_returns)
axes[2].set_title("Daily Percentage Returns")
axes[2].set_ylabel("Return (%)")

plt.tight_layout()
plt.show()

print(f"Average closing price: ${df['Close'].mean():.2f}")
print(f"Minimum closing price: ${df['Close'].min():.2f}")
print(f"Maximum closing price: ${df['Close'].max():.2f}")
print(f"Average daily return: {daily_returns.mean():.4f}%")
print(f"Daily return volatility: {daily_returns.std():.4f}%")"""),
("markdown", """## 4. Feature Engineering and Preprocessing

The preprocessing pipeline creates:
- Daily returns
- 7-day moving average
- 30-day moving average
- 7-day rolling volatility

Rolling features require historical observations, so early rows are unavailable for some calculations. The time order is preserved throughout the project."""),
("code", """features = df.copy()
features["Daily_Return"] = features["Close"].pct_change()
features["MA_7"] = features["Close"].rolling(7).mean()
features["MA_30"] = features["Close"].rolling(30).mean()
features["Volatility_7"] = features["Daily_Return"].rolling(7).std()

display(features.tail())
print("Rows before feature calculations:", len(df))
print("Rows with complete engineered features:", len(features.dropna()))

plt.figure(figsize=(14, 6))
plt.plot(features["Date"], features["Close"], label="Close", alpha=0.7)
plt.plot(features["Date"], features["MA_7"], label="7-day MA")
plt.plot(features["Date"], features["MA_30"], label="30-day MA")
plt.title("Tesla Closing Price and Moving Averages")
plt.xlabel("Date")
plt.ylabel("Price (USD)")
plt.legend()
plt.show()"""),
("markdown", """## 5. Time-Series Sequence Preparation

The forecasting pipeline uses:
- A 60-trading-day lookback window.
- Chronological training, validation and test partitions.
- Separate prediction horizons of 1, 5 and 10 trading days.
- Scaling fitted on training data to avoid using future observations to fit the scaler.

The project scripts save the prepared sequences in `data/sequences/`."""),
("code", """sequence_dir = DATA_DIR / "sequences"

if sequence_dir.exists():
    split_file = sequence_dir / "split_information.json"
    if split_file.exists():
        split_info = json.loads(split_file.read_text(encoding="utf-8"))
        print("Saved split information:")
        print(json.dumps(split_info, indent=2))
    for horizon in [1, 5, 10]:
        file = sequence_dir / f"horizon_{horizon}.npz"
        if file.exists():
            with np.load(file) as data:
                print(f"\\n{horizon}-day horizon")
                for key in data.files:
                    print(key, data[key].shape)
else:
    print("Sequence files not found. Run prepare_sequence.py.")"""),
("markdown", """## 6. Model Training: SimpleRNN and LSTM

The project trains SimpleRNN and LSTM models for 1-, 5- and 10-trading-day horizons.

The neural network architecture uses a recurrent layer, dropout regularization and dense output layers. Training uses chronological data, early stopping and model checkpoints.

### Reproducibility option
The complete pipeline can be rerun below. It may take considerable time, especially during hyperparameter tuning. Leave the setting as `False` to inspect the results already generated."""),
("code", """RUN_FULL_PIPELINE = False  # Change to True to rerun every pipeline script.

pipeline_scripts = [
    "data_validation.py",
    "eda.py",
    "preprocessing.py",
    "prepare_sequence.py",
    "train_models.py",
    "evaluate_models.py",
    "hyperparameter_tuning.py",
    "train_tune_model.py",
    "visualize_results.py"
]

if RUN_FULL_PIPELINE:
    for script in pipeline_scripts:
        script_path = ROOT / script
        if not script_path.exists():
            raise FileNotFoundError(f"Missing pipeline script: {script}")
        print(f"\\nRunning {script} ...")
        subprocess.run(
            [sys.executable, str(script_path)],
            cwd=ROOT,
            check=True
        )
    print("\\nPipeline completed successfully.")
else:
    print("Using existing project outputs.")
    print("Set RUN_FULL_PIPELINE = True to rerun the complete pipeline.")"""),
("markdown", """## 7. Hyperparameter Tuning

GridSearchCV with TimeSeriesSplit evaluates combinations of:
- LSTM units
- Dropout rate
- Learning rate

Scaling is performed separately within each cross-validation training fold in the corrected tuning implementation. This helps prevent information leakage between folds."""),
("code", """tuning_file = REPORT_DIR / "best_hyperparameters.json"
if tuning_file.exists():
    best_params = json.loads(tuning_file.read_text(encoding="utf-8"))
    print("Best hyperparameter configuration:")
    print(json.dumps(best_params, indent=2))
else:
    print("Tuning results not found. Run hyperparameter_tuning.py.")

tuning_results_file = REPORT_DIR / "hyperparameter_tuning_results.csv"
if tuning_results_file.exists():
    tuning_results = pd.read_csv(tuning_results_file)
    display(tuning_results.head(10))"""),
("markdown", """## 8. Model Evaluation and Comparison

Models are evaluated using:
- **MAE:** Mean Absolute Error, in USD.
- **RMSE:** Root Mean Squared Error, in USD.
- **MAPE:** Mean Absolute Percentage Error.
- **R²:** Coefficient of determination.

A persistence baseline predicts that the future closing price will equal the most recently observed closing price. This is an important benchmark for time-series forecasting."""),
("code", """evaluation_file = REPORT_DIR / "model_evaluation_results.csv"

if not evaluation_file.exists():
    raise FileNotFoundError("Evaluation results not found. Run evaluate_models.py.")

results = pd.read_csv(evaluation_file)
display(results)

one_day = results[
    results.astype(str).apply(
        lambda col: col.str.contains("1", case=False, na=False)
    ).any(axis=1)
]
print("Full evaluation table loaded. Inspect the horizon/model columns above.")"""),
("markdown", """## 9. Tuned LSTM Evaluation

The tuned one-day LSTM is evaluated separately and compared with the original LSTM and persistence baseline. Hyperparameter tuning does not guarantee improved test performance; the untouched test set determines the final comparison."""),
("code", """tuned_file = REPORT_DIR / "tuned_lstm_evaluation.csv"
if tuned_file.exists():
    tuned_results = pd.read_csv(tuned_file)
    display(tuned_results)
else:
    print("Tuned LSTM evaluation file not found.")

comparison_file = REPORT_DIR / "final_1day_model_comparison.csv"
if comparison_file.exists():
    comparison = pd.read_csv(comparison_file)
    display(comparison)
    metric_columns = [
        c for c in comparison.columns
        if any(metric in c.lower() for metric in ["mae", "rmse", "mape"])
    ]
    print("Comparison metrics:", metric_columns)"""),
("markdown", """## 10. Prediction Visualization

The following cell displays the saved tuned LSTM predictions, if available. These are historical test-period predictions, not current or future live stock quotes."""),
("code", """prediction_file = REPORT_DIR / "tuned_lstm_1day_predictions.csv"

if prediction_file.exists():
    predictions = pd.read_csv(prediction_file)
    display(predictions.head())

    actual_col = next(
        (c for c in predictions.columns if "actual" in c.lower()),
        None
    )
    predicted_col = next(
        (c for c in predictions.columns if "predicted" in c.lower()),
        None
    )

    if actual_col and predicted_col:
        plt.figure(figsize=(14, 6))
        plt.plot(predictions[actual_col].values, label="Actual")
        plt.plot(predictions[predicted_col].values, label="Tuned LSTM")
        plt.title("Actual vs Tuned LSTM Predicted Closing Prices")
        plt.xlabel("Test observation")
        plt.ylabel("Closing price (USD)")
        plt.legend()
        plt.show()
    else:
        print("Could not identify actual/predicted columns:", predictions.columns.tolist())
else:
    print("Prediction file not found.")"""),
("markdown", """## 11. Findings and Conclusion

The completed experiments show that:
- LSTM performed better than SimpleRNN in the baseline neural-network comparison across the validation results.
- The persistence baseline outperformed the neural networks on the held-out test set for all three forecast horizons.
- The tuned one-day LSTM did not outperform the original one-day LSTM or persistence baseline on the test set.
- Forecast errors increased as the prediction horizon became longer.

### Important limitations
1. The dataset ends on 3 February 2020 and does not represent current market conditions.
2. Historical price patterns alone cannot account for all market-moving events.
3. Stock prices are affected by economic conditions, company announcements, investor sentiment and unexpected events.
4. Good historical fit does not guarantee future investment performance.
5. This project is an educational forecasting experiment, not financial advice or a trading recommendation.

### Future Enhancements
- Update the dataset with a reliable, documented data source.
- Explore additional market indicators and external economic variables.
- Investigate news sentiment as an additional feature.
- Evaluate walk-forward validation and retraining strategies.
- Monitor performance on genuinely newer unseen data.

**Final conclusion:** The persistence baseline is a strong benchmark for this dataset. The results demonstrate why time-series models must be evaluated against simple baselines and why honest test-set reporting is essential.""")
]

for cell_type, source in cells:
    if cell_type == "markdown":
        notebook.cells.append(nbf.v4.new_markdown_cell(source))
    else:
        notebook.cells.append(nbf.v4.new_code_cell(source))

output_path = Path("notebooks") / "Tesla_Stock_Prediction.ipynb"
output_path.parent.mkdir(exist_ok=True)
nbf.write(notebook, output_path)

print(f"Notebook created: {output_path.resolve()}")
print(f"Total cells: {len(notebook.cells)}")
