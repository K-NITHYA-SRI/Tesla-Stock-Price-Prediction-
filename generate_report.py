
from pathlib import Path
import pandas as pd
import numpy as np

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, PageBreak,
    Image, Table, TableStyle, KeepTogether
)
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics


# =========================================================
# 1. PROJECT PATHS
# =========================================================

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

OUTPUT = REPORTS / "Tesla_Stock_Prediction_Final_Report.pdf"
REPORTS.mkdir(exist_ok=True)


# =========================================================
# 2. LOAD ACTUAL PROJECT RESULTS
# =========================================================

evaluation_path = REPORTS / "model_evaluation_results.csv"
tuned_path = REPORTS / "tuned_lstm_evaluation.csv"
tuning_path = REPORTS / "hyperparameter_tuning_results.csv"

evaluation = pd.read_csv(evaluation_path)
tuned = pd.read_csv(tuned_path)
tuning = pd.read_csv(tuning_path)

raw = pd.read_csv(DATA / "TSLA.csv")
processed = pd.read_csv(DATA / "TSLA_preprocessed.csv")

raw["Date"] = pd.to_datetime(raw["Date"])
processed["Date"] = pd.to_datetime(processed["Date"])

assert len(evaluation) == 9, "Expected 9 evaluation records."
assert {"MAE", "RMSE", "MAPE", "R2"}.issubset(evaluation.columns)

# Actual dataset information
first_date = raw["Date"].min().strftime("%d %B %Y")
last_date = raw["Date"].max().strftime("%d %B %Y")

raw_rows = len(raw)
processed_rows = len(processed)
raw_columns = len(raw.columns)

avg_close = raw["Close"].mean()
min_close = raw["Close"].min()
max_close = raw["Close"].max()
avg_volume = raw["Volume"].mean()

best_tuning = pd.read_json(
    REPORTS / "best_hyperparameters.json",
    typ="series"
)


# =========================================================
# 3. DOCUMENT STYLES
# =========================================================

NAVY = colors.HexColor("#14243A")
BLUE = colors.HexColor("#245B8F")
RED = colors.HexColor("#E82127")
LIGHT = colors.HexColor("#EDF3F8")
GREY = colors.HexColor("#5D6875")
DARK = colors.HexColor("#202B38")

styles = getSampleStyleSheet()

styles.add(ParagraphStyle(
    name="CoverTitle",
    parent=styles["Title"],
    fontName="Helvetica-Bold",
    fontSize=27,
    leading=34,
    textColor=NAVY,
    alignment=TA_CENTER,
    spaceAfter=18
))

styles.add(ParagraphStyle(
    name="CoverSubtitle",
    parent=styles["Normal"],
    fontSize=14,
    leading=22,
    textColor=GREY,
    alignment=TA_CENTER
))

styles.add(ParagraphStyle(
    name="Section",
    parent=styles["Heading1"],
    fontName="Helvetica-Bold",
    fontSize=18,
    leading=23,
    textColor=NAVY,
    spaceBefore=12,
    spaceAfter=12
))

styles.add(ParagraphStyle(
    name="Subsection",
    parent=styles["Heading2"],
    fontSize=12,
    leading=16,
    textColor=BLUE,
    spaceBefore=9,
    spaceAfter=6
))

styles.add(ParagraphStyle(
    name="BodyCustom",
    parent=styles["BodyText"],
    fontSize=9.5,
    leading=15,
    alignment=TA_JUSTIFY,
    textColor=DARK,
    spaceAfter=8
))

styles.add(ParagraphStyle(
    name="SmallNote",
    parent=styles["Normal"],
    fontSize=8,
    leading=11,
    textColor=GREY
))


# =========================================================
# 4. HELPER FUNCTIONS
# =========================================================

story = []

def paragraph(text, style="BodyCustom"):
    story.append(Paragraph(text, styles[style]))

def heading(text):
    story.append(Paragraph(text, styles["Section"]))

def subheading(text):
    story.append(Paragraph(text, styles["Subsection"]))

def gap(height=7):
    story.append(Spacer(1, height * mm))

def add_chart(filename, caption, width=165*mm):
    path = FIGURES / filename

    if not path.exists():
        paragraph(
            f"Figure unavailable: {filename}",
            "SmallNote"
        )
        return

    img = Image(str(path))
    ratio = img.imageHeight / img.imageWidth
    img.drawWidth = width
    img.drawHeight = width * ratio

    story.append(img)
    story.append(Spacer(1, 2*mm))
    paragraph(f"<b>{caption}</b>", "SmallNote")
    gap(5)

def make_table(data, widths=None):
    converted = []

    for row in data:
        converted.append([
            Paragraph(str(value), styles["SmallNote"])
            for value in row
        ])

    table = Table(
        converted,
        colWidths=widths,
        repeatRows=1
    )

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CCD5DF")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, LIGHT]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))

    story.append(table)
    gap(6)


def footer(canvas, doc):
    canvas.saveState()

    if doc.page > 1:
        canvas.setStrokeColor(colors.HexColor("#D7DEE7"))
        canvas.line(20*mm, 15*mm, 190*mm, 15*mm)

        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(GREY)

        canvas.drawString(
            20*mm, 10*mm,
            "Tesla Stock Price Prediction |"
        )

        canvas.drawRightString(
            190*mm, 10*mm,
            f"Page {doc.page}"
        )

    canvas.restoreState()


# =========================================================
# 5. COVER PAGE
# =========================================================


gap(35)

paragraph(
    "TESLA STOCK PRICE<br/>PREDICTION",
    "CoverTitle"
)

gap(8)

paragraph(
    "A Comparative Study of SimpleRNN, LSTM and "
    "Persistence-Based Forecasting",
    "CoverSubtitle"
)

gap(25)

# Decorative Tesla project image
add_chart(
    "01_closing_price.png",
    "Historical Tesla closing-price trend.",
    width=125*mm
)

gap(20)

paragraph(
    "PROJECT REPORT",
    "CoverSubtitle"
)

gap(12)

paragraph(
    "<b>Submitted by</b><br/><br/>"
    "<b>K Nithya Sri</b>",
    "CoverSubtitle"
)

story.append(PageBreak())

story.append(Spacer(1, 5*mm))



# =========================================================
# 6. ABSTRACT
# =========================================================

heading("ABSTRACT")

paragraph(
    "This project presents a historical stock-price forecasting "
    "system for Tesla Inc. using time-series analysis and recurrent "
    "neural networks. The study investigates the ability of "
    "Simple Recurrent Neural Networks (SimpleRNN) and Long Short-Term "
    "Memory (LSTM) networks to estimate future closing prices from "
    "historical observations."
)

paragraph(
    "The dataset contains 2,416 observations covering the period "
    f"{first_date} to {last_date}. Data preprocessing, exploratory "
    "analysis, feature engineering, chronological dataset splitting "
    "and Min-Max scaling were performed before model training. "
    "Forecasting experiments were conducted for one-day, five-day "
    "and ten-day horizons using a 60-observation lookback window."
)

paragraph(
    "A persistence forecasting method was included as a baseline. "
    "The experimental results show that the persistence baseline "
    "achieved lower error across all three forecast horizons than "
    "the neural-network models. The LSTM model generally performed "
    "better than SimpleRNN, but did not outperform the baseline. "
    "These findings demonstrate the importance of comparing "
    "machine-learning models against simple statistical benchmarks."
)

paragraph(
    "<b>Keywords:</b> Tesla, Stock Price Prediction, Time Series, "
    "SimpleRNN, LSTM, Deep Learning, Forecasting, Python."
)


# =========================================================
# 7. INTRODUCTION
# =========================================================

heading("1. INTRODUCTION")

paragraph(
    "Financial markets generate sequential data influenced by "
    "economic conditions, company performance, investor behaviour "
    "and market sentiment. Stock-price forecasting is challenging "
    "because financial time series may contain noise, volatility, "
    "non-linear relationships and changing market patterns."
)

paragraph(
    "Deep-learning methods provide tools for modelling sequential "
    "data. Recurrent neural networks process information across "
    "time steps, while LSTM networks introduce gated memory "
    "mechanisms to learn longer-term dependencies."
)

paragraph(
    "This project investigates whether recurrent neural networks "
    "can learn useful patterns from Tesla historical closing prices "
    "and compares their performance with a persistence baseline."
)

subheading("1.1 Problem Statement")

paragraph(
    "The objective is to develop and evaluate forecasting models "
    "that use a sequence of historical Tesla closing prices to "
    "predict a future closing-price observation at different "
    "forecast horizons."
)

subheading("1.2 Project Objectives")

for item in [
    "Analyse historical Tesla stock-price data.",
    "Validate and preprocess the dataset.",
    "Perform exploratory data analysis and feature engineering.",
    "Prepare chronological time-series sequences.",
    "Train SimpleRNN and LSTM forecasting models.",
    "Tune LSTM hyperparameters using time-series cross-validation.",
    "Compare models using MAE, RMSE, MAPE and R-squared.",
    "Develop an interactive Streamlit dashboard for result exploration."
]:
    paragraph("&#8226; " + item)

subheading("1.3 Scope")

paragraph(
    "The project is an educational historical-data forecasting "
    "experiment. It does not provide live stock prices, investment "
    "recommendations or verified future market forecasts."
)


# =========================================================
# 8. DATASET
# =========================================================

heading("2. DATASET DESCRIPTION")

paragraph(
    "The project uses a historical Tesla stock dataset containing "
    "daily market observations. The raw dataset contains OHLCV "
    "information: Open, High, Low, Close, Adjusted Close and Volume."
)

dataset_rows = [
    ["Attribute", "Value"],
    ["Total observations", f"{raw_rows:,}"],
    ["Number of columns", str(raw_columns)],
    ["Starting date", first_date],
    ["Ending date", last_date],
    ["Average closing price", f"${avg_close:.2f}"],
    ["Minimum closing price", f"${min_close:.2f}"],
    ["Maximum closing price", f"${max_close:.2f}"],
    ["Average trading volume", f"{avg_volume:,.0f}"],
    ["Preprocessed observations", f"{processed_rows:,}"]
]

make_table(dataset_rows, [65*mm, 105*mm])

paragraph(
    "The raw dataset was checked for missing values, duplicate "
    "records, duplicate dates and invalid price or volume values. "
    "The preprocessed dataset contains fewer observations because "
    "rolling-window feature calculations require an initial history "
    "period. The reduction is not interpreted as random data loss."
)

add_chart(
    "01_closing_price.png",
    "Figure 2.1: Historical closing price."
)

add_chart(
    "02_trading_volume.png",
    "Figure 2.2: Historical trading volume."
)


# =========================================================
# 9. PREPROCESSING AND EDA
# =========================================================

heading("3. DATA PREPROCESSING AND EXPLORATORY ANALYSIS")

paragraph(
    "The Date column was converted to a datetime representation "
    "and observations were arranged chronologically. The closing "
    "price was selected as the primary forecasting target."
)

subheading("3.1 Feature Engineering")

paragraph(
    "The preprocessing pipeline generated additional indicators "
    "to describe historical price behaviour:"
)

for item in [
    "Daily Return: percentage change in closing price.",
    "Moving Average (7 days): short-term trend indicator.",
    "Moving Average (30 days): longer-term trend indicator.",
    "Volatility (7 days): rolling variation in daily returns."
]:
    paragraph("&#8226; " + item)

add_chart(
    "03_moving_averages.png",
    "Figure 3.1: Closing price with moving averages."
)

add_chart(
    "04_daily_returns.png",
    "Figure 3.2: Daily percentage returns."
)

add_chart(
    "05_correlation_heatmap.png",
    "Figure 3.3: Correlation heatmap of numerical variables."
)


# =========================================================
# 10. METHODOLOGY
# =========================================================

heading("4. METHODOLOGY")

subheading("4.1 Sequence Preparation")

paragraph(
    "A sliding-window approach was used to transform the time "
    "series into supervised learning samples. Each input contains "
    "the previous 60 trading observations. Separate targets were "
    "prepared for one-day, five-day and ten-day forecasting."
)

subheading("4.2 Chronological Data Splitting")

paragraph(
    "The observations were divided chronologically into training, "
    "validation and testing partitions. The split contained "
    "1,670 training observations, 358 validation observations "
    "and 359 testing observations before sequence-window adjustment."
)

paragraph(
    "The scaler was fitted using training data only and then "
    "applied to validation and testing data. This prevents "
    "information from future partitions influencing the scaling "
    "parameters."
)

subheading("4.3 SimpleRNN Architecture")

paragraph(
    "The SimpleRNN model uses a recurrent layer with 64 units, "
    "followed by dropout regularisation, a dense hidden layer "
    "with 32 ReLU units and a single output neuron. The model "
    "was trained using the Adam optimiser and mean squared error "
    "loss."
)

subheading("4.4 LSTM Architecture")

paragraph(
    "The LSTM architecture follows the same general structure, "
    "using an LSTM recurrent layer with 64 units. Its gated memory "
    "mechanism is designed to capture temporal dependencies "
    "across the input sequence."
)

subheading("4.5 Training Strategy")

paragraph(
    "Training used early stopping, model checkpointing and "
    "learning-rate reduction on validation plateaus. Shuffling "
    "was disabled to preserve temporal ordering."
)

subheading("4.6 Hyperparameter Tuning")

paragraph(
    "A grid-search experiment used TimeSeriesSplit with three "
    "chronological folds. Fold-specific scaling was performed "
    "within the estimator to reduce validation leakage. The "
    "selected configuration was:"
)

paragraph(
    f"<b>Selected configuration:</b> {best_tuning.to_dict()}",
)

paragraph(
    "The tuned model was subsequently evaluated on the held-out "
    "test partition. Its results are reported separately from "
    "the original LSTM model."
)


# =========================================================
# 11. EVALUATION METRICS
# =========================================================

heading("5. EVALUATION METRICS")

paragraph(
    "The models were evaluated using four commonly used regression "
    "metrics:"
)

for item in [
    "<b>MAE:</b> Mean Absolute Error, measuring average absolute prediction error.",
    "<b>RMSE:</b> Root Mean Squared Error, penalising larger errors.",
    "<b>MAPE:</b> Mean Absolute Percentage Error, expressing error as a percentage.",
    "<b>R-squared:</b> A measure of explained variation relative to the test target mean."
]:
    paragraph("&#8226; " + item)

paragraph(
    "Lower MAE, RMSE and MAPE values indicate smaller prediction "
    "errors. Higher R-squared values indicate a closer fit relative "
    "to the test-set mean benchmark."
)


# =========================================================
# 12. MODEL RESULTS
# =========================================================

heading("6. EXPERIMENTAL RESULTS")

paragraph(
    "The following table contains the final test-set results "
    "generated by the evaluation script. All monetary errors "
    "are expressed in US dollars."
)

table_data = [
    ["Horizon", "Model", "MAE ($)", "RMSE ($)", "MAPE", "R²"]
]

for _, row in evaluation.iterrows():
    table_data.append([
        f"{int(row['Horizon'])}-day",
        row["Model"],
        f"{row['MAE']:.2f}",
        f"{row['RMSE']:.2f}",
        f"{row['MAPE']:.2f}%",
        f"{row['R2']:.4f}"
    ])

make_table(
    table_data,
    [20*mm, 32*mm, 27*mm, 27*mm, 25*mm, 20*mm]
)

subheading("6.1 One-Day Model Comparison")

add_chart(
    "10_model_comparison_mae.png",
    "Figure 6.1: Model comparison using MAE."
)

add_chart(
    "10_model_comparison_rmse.png",
    "Figure 6.2: Model comparison using RMSE."
)

add_chart(
    "10_model_comparison_mape.png",
    "Figure 6.3: Model comparison using MAPE."
)

subheading("6.2 Actual Versus Predicted Values")

add_chart(
    "07_actual_vs_predicted.png",
    "Figure 6.4: Actual and predicted closing-price comparison."
)

add_chart(
    "08_prediction_error_distribution.png",
    "Figure 6.5: Distribution of prediction errors."
)

subheading("6.3 Tuned LSTM Evaluation")

tuned_data = [
    ["Model", "Horizon", "MAE ($)", "RMSE ($)", "MAPE", "R²"]
]

for _, row in tuned.iterrows():
    tuned_data.append([
        row["Model"],
        f"{int(row['Horizon'])}-day",
        f"{row['MAE']:.2f}",
        f"{row['RMSE']:.2f}",
        f"{row['MAPE']:.2f}%",
        f"{row['R2']:.4f}"
    ])

make_table(
    tuned_data,
    [30*mm, 23*mm, 27*mm, 27*mm, 25*mm, 20*mm]
)

add_chart(
    "09_tuned_lstm_learning_curve.png",
    "Figure 6.6: Tuned LSTM training and validation history."
)


# =========================================================
# 13. DISCUSSION
# =========================================================

heading("7. RESULTS AND DISCUSSION")

paragraph(
    "The persistence baseline achieved the lowest test error "
    "for all three forecast horizons. For the one-day horizon, "
    "its MAE was approximately $7.53, compared with $11.72 for "
    "LSTM and $17.16 for SimpleRNN."
)

paragraph(
    "For the five-day horizon, persistence achieved an MAE of "
    "$17.96, while LSTM and SimpleRNN achieved approximately "
    "$22.38 and $24.20 respectively. For the ten-day horizon, "
    "the persistence baseline again achieved the lowest MAE."
)

paragraph(
    "These results indicate that the neural networks did not "
    "provide an improvement over the simple persistence strategy "
    "on this particular historical test period. A possible "
    "explanation is that short-term stock prices contain strong "
    "autocorrelation, allowing the latest observed closing price "
    "to serve as a competitive baseline."
)

paragraph(
    "The original LSTM performed better than SimpleRNN across "
    "the three tested horizons, suggesting that its memory "
    "mechanism helped capture some temporal structure. However, "
    "the tuned LSTM did not improve upon the original one-day "
    "LSTM result, demonstrating that hyperparameter tuning does "
    "not guarantee better generalisation."
)

add_chart(
    "lstm_1day_prediction.png",
    "Figure 7.1: One-day LSTM prediction."
)

add_chart(
    "simplernn_1day_prediction.png",
    "Figure 7.2: One-day SimpleRNN prediction."
)


# =========================================================
# 14. STREAMLIT DASHBOARD
# =========================================================

heading("8. INTERACTIVE DASHBOARD")

paragraph(
    "A Streamlit dashboard was developed to present the project "
    "results in an interactive format. It contains seven sections:"
)

for item in [
    "Project Overview",
    "Historical Stock Analysis",
    "Exploratory Data Analysis",
    "SimpleRNN Predictions",
    "LSTM Predictions",
    "Tuned LSTM Analysis",
    "Model Evaluation"
]:
    paragraph("&#8226; " + item)

paragraph(
    "The dashboard visualises historical dataset information, "
    "saved predictions, evaluation metrics and generated charts. "
    "It uses the available historical dataset and does not "
    "represent live market data."
)


# =========================================================
# 15. LIMITATIONS
# =========================================================

heading("9. LIMITATIONS AND FUTURE ENHANCEMENTS")

subheading("9.1 Limitations")

for item in [
    "The dataset ends on 03 February 2020 and does not represent current market conditions.",
    "The models use historical closing prices and do not incorporate external market news or sentiment.",
    "Financial markets are affected by factors not represented in the dataset.",
    "The persistence baseline outperformed the neural networks in this experiment.",
    "Results from one historical test period cannot guarantee performance in other market regimes."
]:
    paragraph("&#8226; " + item)

subheading("9.2 Future Enhancements")

for item in [
    "Update the dataset with a clearly documented and reproducible data source.",
    "Include technical indicators and additional market variables.",
    "Investigate walk-forward validation across multiple market periods.",
    "Explore Transformer-based time-series forecasting methods.",
    "Compare against additional statistical forecasting baselines.",
    "Deploy the dashboard and document its environment and limitations."
]:
    paragraph("&#8226; " + item)


# =========================================================
# 16. CONCLUSION
# =========================================================

heading("10. CONCLUSION")

paragraph(
    "This project developed a historical Tesla stock-price "
    "forecasting workflow using Python, data analysis, "
    "SimpleRNN and LSTM models. The implementation covered "
    "data validation, preprocessing, exploratory analysis, "
    "sequence preparation, model training, hyperparameter "
    "tuning, evaluation and interactive visualisation."
)

paragraph(
    "The experimental results showed that LSTM generally "
    "outperformed SimpleRNN, but the persistence baseline "
    "achieved the best results across all three forecast "
    "horizons. This demonstrates why reliable benchmarking "
    "is essential when evaluating machine-learning models."
)

paragraph(
    "The project provides a reproducible educational framework "
    "for studying time-series forecasting and highlights the "
    "challenges of predicting financial market behaviour."
)


# =========================================================
# 17. REFERENCES
# =========================================================

heading("11. REFERENCES")

references = [
    "Hochreiter, S. and Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation, 9(8), 1735–1780.",
    "Goodfellow, I., Bengio, Y. and Courville, A. (2016). Deep Learning. MIT Press.",
    "TensorFlow Documentation: https://www.tensorflow.org/",
    "Scikit-learn Documentation: https://scikit-learn.org/",
    "Pandas Documentation: https://pandas.pydata.org/",
    "Streamlit Documentation: https://docs.streamlit.io/",
    "Project dataset: Tesla historical stock-price CSV supplied for this project; source and date coverage should be verified against the original dataset provider."
]

for i, ref in enumerate(references, 1):
    paragraph(f"{i}. {ref}")


# =========================================================
# 18. GENERATE PDF
# =========================================================

doc = SimpleDocTemplate(
    str(OUTPUT),
    pagesize=A4,
    rightMargin=20*mm,
    leftMargin=20*mm,
    topMargin=20*mm,
    bottomMargin=22*mm,
    title="Tesla Stock Price Prediction - Final Project Report",
    author="B.Tech Computer Engineering Project"
)

doc.build(
    story,
    onFirstPage=footer,
    onLaterPages=footer
)

print("\n" + "=" * 60)
print("TESLA PROJECT REPORT GENERATED")
print("=" * 60)
print("Output:", OUTPUT)
print("Evaluation records:", len(evaluation))
print("Dataset observations:", raw_rows)
print("Figures directory:", FIGURES)
print("PDF size:", f"{OUTPUT.stat().st_size:,} bytes")
print("\nREPORT GENERATION COMPLETED!")
