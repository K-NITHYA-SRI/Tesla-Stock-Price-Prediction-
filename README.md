# 🚗 Tesla Stock Price Prediction Using Deep Learning

A time-series forecasting project that analyzes historical Tesla (TSLA) stock prices and compares SimpleRNN, LSTM, and tuned LSTM models across 1-day, 5-day, and 10-day prediction horizons.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.69-red)
![Status](https://img.shields.io/badge/Project-Completed-success)
## 🚀 Live Demo

**Access the deployed Tesla AI Dashboard:**

[Launch Tesla Stock Price Prediction Dashboard](https://urzdp5emqyafor5dz6gnem.streamlit.app/)

## 📌 Project Overview

This project explores historical Tesla stock-price behavior using Python, machine learning, and deep learning.

It implements recurrent neural network architectures to study whether historical closing-price patterns can help forecast future closing prices.

The project includes data validation, exploratory data analysis, feature engineering, chronological data splitting, model training, hyperparameter tuning, evaluation, and an interactive Streamlit dashboard.

**Important:** The supplied dataset covers 29 June 2010 to 3 February 2020. This is a historical research project, not a live stock-price application or a verified future-price forecasting service.

## 🎯 Objectives

- Analyze historical Tesla stock prices.
- Validate and preprocess financial time-series data.
- Perform exploratory data analysis and visualization.
- Engineer moving-average, daily-return, and volatility features.
- Prepare sequences for 1-day, 5-day, and 10-day forecasting.
- Train SimpleRNN and LSTM models.
- Tune LSTM hyperparameters using GridSearchCV and TimeSeriesSplit.
- Compare neural networks against a persistence baseline.
- Develop an interactive Streamlit dashboard.

## 📊 Dataset

**Source:** Supplied historical Tesla stock CSV dataset.

| Attribute | Details |
|---|---|
| Company | Tesla Inc. |
| Stock symbol | TSLA |
| Original observations | 2,416 |
| Original features | 7 |
| Start date | 29 June 2010 |
| End date | 3 February 2020 |
| Prediction target | Close |
| Forecast horizons | 1, 5, 10 trading days |

Dataset columns:

- Date
- Open
- High
- Low
- Close
- Adj Close
- Volume

The dataset is included in the `data/` directory.

## 🧹 Data Preprocessing and Feature Engineering

The preprocessing workflow includes:

1. Date conversion and chronological sorting.
2. Missing-value and duplicate checks.
3. Validation of stock prices and trading volume.
4. Daily-return calculation.
5. 7-day and 30-day moving averages.
6. 7-day rolling volatility.
7. Chronological training, validation, and testing splits.
8. MinMax scaling fitted on training observations.

The processed dataset contains 2,387 observations after rolling-feature preparation.

## 🧠 Models Implemented

### 1. SimpleRNN
A recurrent neural network used as a baseline deep-learning architecture.

### 2. LSTM
Long Short-Term Memory networks designed to learn longer-term dependencies in sequential data.

### 3. Tuned LSTM
An optimized one-day LSTM using GridSearchCV with TimeSeriesSplit.

The hyperparameter search evaluates:

- Number of LSTM units
- Dropout rate
- Learning rate

### 4. Persistence Baseline
A simple benchmark that predicts the future closing price using the most recently observed closing price.

A baseline comparison is essential to determine whether complex neural networks actually improve forecasting performance.

## 📈 Model Evaluation

The models were evaluated using MAE, RMSE, MAPE, and R².

### One-day forecast results

| Model | MAE ($) | RMSE ($) | MAPE |
|---|---:|---:|---:|
| Persistence | 7.5315 | 12.8505 | 2.4286% |
| SimpleRNN | 17.1631 | 29.9255 | 4.8085% |
| LSTM | 11.7214 | 18.5757 | 3.6699% |
| Tuned LSTM | 13.4358 | 21.3462 | 4.1874% |

**Key findings:**

- LSTM performed better than SimpleRNN in the one-day test comparison.
- The persistence baseline outperformed all neural-network models.
- Hyperparameter tuning did not improve the original LSTM's one-day test performance.
- Forecast errors generally increased with longer prediction horizons.

These findings are reported honestly rather than presenting deep learning as automatically superior.

## 🖥️ Streamlit Dashboard

The project includes an interactive dashboard with seven sections:

1. Project Overview
2. Historical Stock Analysis
3. Exploratory Data Analysis
4. SimpleRNN Predictions
5. LSTM Predictions
6. Tuned LSTM Analysis
7. Model Evaluation

To run the dashboard:

```bash
streamlit run app.py
```

## Project Screenshots

Screenshots of the interactive Tesla Stock Prediction dashboard.

<table><tr>
<td align="center"><img src="screenshots/Exploratory%20data%20analysis%202.png" width="420" alt="Exploratory Data Analysis 2"><br><b>Exploratory Data Analysis 2</b></td>
<td align="center"><img src="screenshots/Exploratory%20data%20analysis.png" width="420" alt="Exploratory Data Analysis"><br><b>Exploratory Data Analysis</b></td>
</tr><tr>
<td align="center"><img src="screenshots/Historic%20Stock%20Analysis%202.png" width="420" alt="Historic Stock Analysis 2"><br><b>Historic Stock Analysis 2</b></td>
<td align="center"><img src="screenshots/Historic%20Stock%20Analysis.png" width="420" alt="Historic Stock Analysis"><br><b>Historic Stock Analysis</b></td>
</tr><tr>
<td align="center"><img src="screenshots/LSTM%20predictions.png" width="420" alt="Lstm Predictions"><br><b>Lstm Predictions</b></td>
<td align="center"><img src="screenshots/Model%20Evaluation%20.png" width="420" alt="Model Evaluation "><br><b>Model Evaluation </b></td>
</tr><tr>
<td align="center"><img src="screenshots/project%20overview.png" width="420" alt="Project Overview"><br><b>Project Overview</b></td>
<td align="center"><img src="screenshots/Simple%20RNN%20Prediction.png" width="420" alt="Simple Rnn Prediction"><br><b>Simple Rnn Prediction</b></td>
</tr><tr>
<td align="center"><img src="screenshots/Tuned%20LSTM%20Analysis%202.png" width="420" alt="Tuned Lstm Analysis 2"><br><b>Tuned Lstm Analysis 2</b></td>
<td align="center"><img src="screenshots/Tuned%20LSTM%20Analysis.png" width="420" alt="Tuned Lstm Analysis"><br><b>Tuned Lstm Analysis</b></td>
</tr></table>

## 🗂️ Project Structure

```text
Tesla_Stock_Prediction/
│
├── data/
│   ├── TSLA.csv
│   ├── TSLA_preprocessed.csv
│   └── sequences/
│
├── models/
│   ├── price_scaler.pkl
│   ├── simplernn_1day.keras
│   ├── simplernn_5day.keras
│   ├── simplernn_10day.keras
│   ├── lstm_1day.keras
│   ├── lstm_5day.keras
│   ├── lstm_10day.keras
│   └── tuned_lstm_1day.keras
│
├── notebooks/
│   └── Tesla_Stock_Prediction.ipynb
│
├── reports/
│   ├── figures/
│   ├── model_evaluation_results.csv
│   ├── hyperparameter_tuning_results.csv
│   └── tuned_lstm_evaluation.csv
│
├── screenshots/
│
├── app.py
├── data_validation.py
├── eda.py
├── preprocessing.py
├── prepare_sequence.py
├── train_models.py
├── evaluate_models.py
├── hyperparameter_tuning.py
├── train_tune_model.py
├── visualize_results.py
├── build_notebook.py
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.12
- Git
- VS Code (recommended)

### 1. Clone the repository

```bash
git clone https://github.com/K-NITHYA-SRI/Tesla-Stock-Price-Prediction-.git
cd Tesla_Stock_Prediction
```

The repository is publicly available on GitHub.

### 2. Create a virtual environment

Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the dashboard

```bash
streamlit run app.py
```

### 5. Open the Jupyter Notebook

```bash
jupyter notebook
```

Open `notebooks/Tesla_Stock_Prediction.ipynb`.

## 🔬 Reproducibility

The project includes individual scripts for data validation, EDA, preprocessing, sequence preparation, training, evaluation, tuning, and visualization.

Run the scripts in this order when reproducing the pipeline:

1. `data_validation.py`
2. `eda.py`
3. `preprocessing.py`
4. `prepare_sequence.py`
5. `train_models.py`
6. `evaluate_models.py`
7. `hyperparameter_tuning.py`
8. `train_tune_model.py`
9. `visualize_results.py`

Deep-learning training and hyperparameter tuning may take time.

## ⚠️ Limitations

- The dataset ends on 3 February 2020.
- The project does not use live market data.
- Historical closing prices alone cannot represent all market influences.
- The persistence baseline outperformed the tested neural networks.
- Historical performance does not guarantee future accuracy.

## 🚀 Future Enhancements

- Integrate a reliable and documented source of updated market data.
- Experiment with additional financial indicators.
- Explore news-sentiment analysis.
- Implement walk-forward evaluation.
- Investigate multivariate LSTM architectures.
- Monitor performance on newer unseen market data.
- Expand the dashboard with live market-data integration.

## 👩‍💻 Technologies Used

Python | Pandas | NumPy | Matplotlib | Seaborn | Scikit-learn | TensorFlow/Keras | SciKeras | Streamlit | Plotly | Jupyter Notebook

## 📄 Disclaimer

This project is developed for educational and academic purposes. It is not financial advice, an investment recommendation, or a guarantee of future Tesla stock prices.