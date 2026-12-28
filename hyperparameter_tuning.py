
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
import numpy as np
import pandas as pd
import tensorflow as tf

from pathlib import Path
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.preprocessing import MinMaxScaler
from scikeras.wrappers import KerasRegressor
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dropout, Dense
from tensorflow.keras.optimizers import Adam

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
REPORT_DIR = BASE_DIR / "reports"

SEQUENCE_DIR = DATA_DIR / "sequences"
REPORT_DIR.mkdir(exist_ok=True)

print("=" * 65)
print("TESLA LSTM TUNING - FOLD-WISE SCALING")
print("=" * 65)


# --------------------------------------------------
# 1. LOAD RAW PRICE DATA
# --------------------------------------------------

df = pd.read_csv(DATA_DIR / "TSLA_preprocessed.csv")

prices = df["Close"].to_numpy(dtype=np.float32).reshape(-1, 1)

# Use the same chronological training boundary as the
# original sequence preparation.
n = len(prices)
train_end = int(n * 0.70)

training_prices = prices[:train_end]

# Create 60-day sequences.
LOOKBACK = 60

X = []
y = []

for i in range(LOOKBACK, len(training_prices)):
    X.append(training_prices[i - LOOKBACK:i])
    y.append(training_prices[i])

X = np.asarray(X, dtype=np.float32)
y = np.asarray(y, dtype=np.float32)

print("Raw training sequences:", X.shape)
print("Raw training targets:", y.shape)


# --------------------------------------------------
# 2. CUSTOM ESTIMATOR WITH FOLD-WISE SCALING
# --------------------------------------------------

class FoldScaledLSTM(BaseEstimator, RegressorMixin):

    def __init__(
        self,
        units=32,
        dropout=0.2,
        learning_rate=0.001,
        epochs=20,
        batch_size=32
    ):
        self.units = units
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size

    def fit(self, X, y):

        self.scaler_ = MinMaxScaler()

        # Fit scaler using only the current training fold.
        self.scaler_.fit(X[:, :, 0].reshape(-1, 1))

        X_scaled = self.scaler_.transform(
            X[:, :, 0].reshape(-1, 1)
        ).reshape(X.shape)

        y_scaled = self.scaler_.transform(
            np.asarray(y).reshape(-1, 1)
        )

        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(42)

        self.model_ = Sequential([
            Input(shape=(X.shape[1], X.shape[2])),
            LSTM(self.units),
            Dropout(self.dropout),
            Dense(32, activation="relu"),
            Dense(1)
        ])

        self.model_.compile(
            optimizer=Adam(
                learning_rate=self.learning_rate
            ),
            loss="mse"
        )

        self.model_.fit(
            X_scaled,
            y_scaled,
            epochs=self.epochs,
            batch_size=self.batch_size,
            shuffle=False,
            verbose=0
        )

        return self

    def predict(self, X):

        X_scaled = self.scaler_.transform(
            X[:, :, 0].reshape(-1, 1)
        ).reshape(X.shape)

        predictions_scaled = self.model_.predict(
            X_scaled,
            verbose=0
        )

        return self.scaler_.inverse_transform(
            predictions_scaled
        ).ravel()


# --------------------------------------------------
# 3. TIME SERIES CROSS VALIDATION
# --------------------------------------------------

cv = TimeSeriesSplit(n_splits=3)

estimator = FoldScaledLSTM(
    epochs=20,
    batch_size=32
)

parameter_grid = {
    "units": [32, 64],
    "dropout": [0.2, 0.3],
    "learning_rate": [0.001, 0.0005]
}

print("\nStarting fold-wise GridSearchCV...")
print("Total combinations:", 8)
print("Cross-validation folds:", 3)


# --------------------------------------------------
# 4. GRID SEARCH
# --------------------------------------------------

search = GridSearchCV(
    estimator=estimator,
    param_grid=parameter_grid,
    cv=cv,
    scoring="neg_mean_squared_error",
    n_jobs=1,
    verbose=2,
    error_score="raise"
)

search.fit(X, y.ravel())


# --------------------------------------------------
# 5. RESULTS
# --------------------------------------------------

print("\nBEST HYPERPARAMETERS")
print(search.best_params_)

print(
    "Best CV MSE:",
    -search.best_score_
)

results = pd.DataFrame(search.cv_results_)
results["mean_test_mse"] = -results["mean_test_score"]

results.to_csv(
    REPORT_DIR / "hyperparameter_tuning_results.csv",
    index=False
)

best = {
    "best_parameters": search.best_params_,
    "best_cv_mse": float(-search.best_score_),
    "cross_validation": "3-fold expanding TimeSeriesSplit",
    "scaling": "Scaler fitted separately inside each training fold",
    "forecast_horizon": "1 trading day"
}

with open(
    REPORT_DIR / "best_hyperparameters.json",
    "w"
) as file:
    json.dump(best, file, indent=4)

print("\nFold-wise tuning completed successfully!")
print("Results saved in reports/")
