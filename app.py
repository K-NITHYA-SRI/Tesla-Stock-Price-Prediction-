
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Tesla AI | Stock Price Prediction",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
REPORT_DIR = BASE_DIR / "reports"

# ==========================================================
# THEME AND CSS
# ==========================================================

st.markdown("""
<style>
.stApp {
    background-color: #F1F3F6;
    color: #20242C;
}

[data-testid="stSidebar"] {
    background-color: #191C23;
}

[data-testid="stSidebar"] * {
    color: #F5F6F8;
}

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    padding: 18px;
    border-radius: 12px;
    box-shadow: 0 3px 12px rgba(0,0,0,0.04);
}

.stButton button {
    background-color: #E82127;
    color: white;
    border-radius: 8px;
    border: none;
}

h1, h2, h3 {
    color: #20242C;
}

</style>
""", unsafe_allow_html=True)

# ==========================================================
# DATA LOADING
# ==========================================================

@st.cache_data
def load_stock():
    path = DATA_DIR / "TSLA.csv"

    if not path.exists():
        return None

    df = pd.read_csv(path)

    required = {"Date", "Close"}

    if not required.issubset(df.columns):
        return None

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")

    df = df.dropna(subset=["Date", "Close"])
    df = df.sort_values("Date")
    df = df.drop_duplicates(subset=["Date"])

    return df


@st.cache_data
def load_csv(filename):
    path = REPORT_DIR / filename

    if path.exists():
        return pd.read_csv(path)

    return pd.DataFrame()


stock = load_stock()

if stock is None or stock.empty:
    st.error(
        "Tesla dataset could not be loaded. "
        "Check that data/TSLA.csv exists and contains Date and Close columns."
    )
    st.stop()

evaluation = load_csv("model_evaluation_results.csv")

# ==========================================================
# HERO HEADER
# ==========================================================

def show_hero():

    st.html("""
    <div style="
        background:linear-gradient(120deg,#171A21,#454E5C);
        border-radius:18px;
        padding:35px;
        border-bottom:5px solid #E82127;
        margin-bottom:22px;
    ">

        <p style="
            color:#FF454B;
            font-size:14px;
            font-weight:800;
            letter-spacing:3px;
        ">
            TESLA AI • FINANCIAL INTELLIGENCE
        </p>

        <h1 style="
            color:#FFFFFF;
            font-size:36px;
            font-weight:850;
            margin-top:12px;
        ">
            STOCK PRICE PREDICTION
        </h1>

        <p style="color:#FFFFFF;font-size:16px;">
            Deep Learning · Time-Series Forecasting · Financial Analytics
        </p>

        <p style="
            color:#E0E4EB;
            font-size:12px;
            margin-top:22px;
        ">
            HISTORICAL MARKET ANALYSIS | SIMPLERNN | LSTM
        </p>

    </div>
    """)


# ==========================================================
# HISTORICAL DATA DISCLAIMER
# ==========================================================

def show_disclaimer():

    start = stock["Date"].min().strftime("%d %b %Y")
    end = stock["Date"].max().strftime("%d %b %Y")

    st.html(f"""
    <div style="
        background:#FFF1F0;
        border:1px solid #F2B5B5;
        border-left:6px solid #E82127;
        border-radius:12px;
        padding:17px 20px;
        margin:15px 0 22px 0;
    ">

        <div style="
            color:#B8141A;
            font-size:16px;
            font-weight:800;
        ">
            ⚠ HISTORICAL DATA DISCLAIMER
        </div>

        <div style="
            color:#292D35;
            font-size:14px;
            line-height:1.8;
            margin-top:8px;
        ">
            The available dataset covers
            <b>{start}</b> to <b>{end}</b>.
            Predictions shown in this application are historical
            holdout-test predictions, not live or verified future
            market prices.
        </div>

    </div>
    """)


# ==========================================================
# PREDICTION CHART FUNCTION
# ==========================================================

def show_prediction_chart(df, title):

    required = {"Actual_Close", "Predicted_Close"}

    if df.empty:
        st.warning("Prediction file is not available.")
        return

    if not required.issubset(df.columns):
        st.error("Prediction file has an unexpected column format.")
        st.write("Available columns:", list(df.columns))
        return

    df = df.copy()

    df["Actual_Close"] = pd.to_numeric(
        df["Actual_Close"], errors="coerce"
    )

    df["Predicted_Close"] = pd.to_numeric(
        df["Predicted_Close"], errors="coerce"
    )

    df = df.dropna(subset=["Actual_Close", "Predicted_Close"])

    if df.empty:
        st.warning("No valid prediction records are available.")
        return

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        y=df["Actual_Close"],
        mode="lines",
        name="Actual Price",
        line=dict(color="#20242C", width=2)
    ))

    fig.add_trace(go.Scatter(
        y=df["Predicted_Close"],
        mode="lines",
        name="Predicted Price",
        line=dict(color="#E82127", width=2, dash="dash")
    ))

    fig.update_layout(
        title=title,
        xaxis_title="Test Observation",
        yaxis_title="Closing Price (USD)",
        template="plotly_white",
        hovermode="x unified",
        height=450
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Prediction Records")
    st.dataframe(df, use_container_width=True)


# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.markdown("""
<div style="text-align:center;padding:18px 5px;">
    <div style="font-size:42px;">🚗</div>
    <h2 style="color:white;margin-bottom:0;">TESLA AI</h2>
    <p style="color:#AEB4C0;font-size:12px;">
        STOCK INTELLIGENCE PLATFORM
    </p>
</div>
""", unsafe_allow_html=True)

st.sidebar.divider()

pages = [
    "🏠 Project Overview",
    "📈 Historical Stock Analysis",
    "📊 Exploratory Data Analysis",
    "🔵 SimpleRNN Predictions",
    "🧠 LSTM Predictions",
    "⚙️ Tuned LSTM Analysis",
    "🏆 Model Evaluation"
]

page = st.sidebar.radio("NAVIGATION", pages)

st.sidebar.markdown("""
<div style="
    background:#FFF1F0;
    border-left:5px solid #E82127;
    border-radius:9px;
    padding:13px;
    margin-top:20px;
">
    <div style="color:#B8141A;font-weight:800;font-size:13px;">
        ⚠ HISTORICAL DATA ONLY
    </div>
    <div style="color:#292D35;font-size:12px;line-height:1.6;margin-top:7px;">
        This dashboard does not display live Tesla prices or
        verified future forecasts.
    </div>
</div>
""", unsafe_allow_html=True)


# ==========================================================
# PAGE 1: PROJECT OVERVIEW
# ==========================================================

if page == "🏠 Project Overview":

    show_hero()
    show_disclaimer()

    st.header("Project Overview")

    st.write("""
    This project analyzes historical Tesla stock market data and
    explores deep learning approaches for time-series forecasting.

    SimpleRNN and LSTM models are trained to estimate historical
    holdout-test closing prices across 1-day, 5-day and 10-day
    forecast horizons. Their performance is compared with a
    persistence baseline.
    """)

    st.header("Dataset Snapshot")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Records", f"{len(stock):,}")
    c2.metric("Highest Close", f"${stock['Close'].max():,.2f}")
    c3.metric("Lowest Close", f"${stock['Close'].min():,.2f}")
    c4.metric("Average Close", f"${stock['Close'].mean():,.2f}")

    st.subheader("Tesla Historical Closing Price")

    fig = px.line(
        stock,
        x="Date",
        y="Close",
        title="Historical Tesla Closing Price",
        template="plotly_white"
    )

    fig.update_traces(line_color="#E82127")
    fig.update_layout(height=430)

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Project Components")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        **📊 Data Analysis**
        - Data validation
        - Data preprocessing
        - Exploratory analysis
        - Feature engineering
        """)

    with c2:
        st.markdown("""
        **🧠 Deep Learning**
        - SimpleRNN
        - LSTM
        - Hyperparameter tuning
        - Time-series forecasting
        """)

    with c3:
        st.markdown("""
        **🏆 Evaluation**
        - MAE
        - RMSE
        - MAPE
        - R²
        """)


# ==========================================================
# PAGE 2: HISTORICAL STOCK ANALYSIS
# ==========================================================

elif page == "📈 Historical Stock Analysis":

    st.title("📈 Historical Stock Analysis")
    show_disclaimer()

    st.write("Explore Tesla's historical trading activity.")

    min_date = stock["Date"].min().date()
    max_date = stock["Date"].max().date()

    selected_dates = st.date_input(
        "Select date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )

    if isinstance(selected_dates, (tuple, list)) and len(selected_dates) == 2:

        start_date, end_date = selected_dates

        filtered = stock[
            (stock["Date"].dt.date >= start_date) &
            (stock["Date"].dt.date <= end_date)
        ].copy()

        if filtered.empty:
            st.warning("No records found for the selected dates.")

        else:
            c1, c2, c3 = st.columns(3)

            c1.metric("Records", f"{len(filtered):,}")
            c2.metric("Average Close", f"${filtered['Close'].mean():,.2f}")
            c3.metric("Highest Close", f"${filtered['Close'].max():,.2f}")

            fig = px.line(
                filtered,
                x="Date",
                y="Close",
                title="Tesla Closing Price",
                template="plotly_white"
            )

            fig.update_traces(line_color="#E82127")
            st.plotly_chart(fig, use_container_width=True)

            if "Volume" in filtered.columns:

                fig2 = px.bar(
                    filtered,
                    x="Date",
                    y="Volume",
                    title="Historical Trading Volume",
                    template="plotly_white"
                )

                fig2.update_traces(marker_color="#454E5C")
                st.plotly_chart(fig2, use_container_width=True)

            st.subheader("Historical Dataset")
            st.dataframe(filtered, use_container_width=True)


# ==========================================================
# PAGE 3: EXPLORATORY DATA ANALYSIS
# ==========================================================

elif page == "📊 Exploratory Data Analysis":

    st.title("📊 Exploratory Data Analysis")
    show_disclaimer()

    eda = stock.copy()

    eda["Daily_Return"] = eda["Close"].pct_change() * 100
    eda["MA_7"] = eda["Close"].rolling(7).mean()
    eda["MA_30"] = eda["Close"].rolling(30).mean()
    eda["Volatility_7"] = eda["Daily_Return"].rolling(7).std()

    st.subheader("Moving Average Analysis")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=eda["Date"],
        y=eda["Close"],
        name="Closing Price",
        line=dict(color="#20242C")
    ))

    fig.add_trace(go.Scatter(
        x=eda["Date"],
        y=eda["MA_7"],
        name="7-Day Moving Average",
        line=dict(color="#E82127")
    ))

    fig.add_trace(go.Scatter(
        x=eda["Date"],
        y=eda["MA_30"],
        name="30-Day Moving Average",
        line=dict(color="#2474B5")
    ))

    fig.update_layout(
        template="plotly_white",
        height=450,
        xaxis_title="Date",
        yaxis_title="Price (USD)"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Daily Returns")

    fig2 = px.line(
        eda,
        x="Date",
        y="Daily_Return",
        title="Daily Percentage Returns",
        template="plotly_white"
    )

    fig2.update_traces(line_color="#E82127")
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Rolling Volatility")

    fig3 = px.line(
        eda,
        x="Date",
        y="Volatility_7",
        title="7-Day Rolling Volatility",
        template="plotly_white"
    )

    fig3.update_traces(line_color="#2474B5")
    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Feature Correlation")

    numeric = eda.select_dtypes(include=np.number)

    fig4 = px.imshow(
        numeric.corr(),
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Correlation Heatmap"
    )

    st.plotly_chart(fig4, use_container_width=True)


# ==========================================================
# PAGE 4: SIMPLERNN PREDICTIONS
# ==========================================================

elif page == "🔵 SimpleRNN Predictions":

    st.title("🔵 SimpleRNN Prediction Analysis")
    show_disclaimer()

    horizon = st.selectbox(
        "Select forecast horizon",
        ["1 Day", "5 Days", "10 Days"]
    )

    days = horizon.split()[0]

    predictions = load_csv(
        f"simplernn_{days}day_predictions.csv"
    )

    show_prediction_chart(
        predictions,
        f"SimpleRNN: {horizon} Historical Test Predictions"
    )


# ==========================================================
# PAGE 5: LSTM PREDICTIONS
# ==========================================================

elif page == "🧠 LSTM Predictions":

    st.title("🧠 LSTM Prediction Analysis")
    show_disclaimer()

    horizon = st.selectbox(
        "Select forecast horizon",
        ["1 Day", "5 Days", "10 Days"]
    )

    days = horizon.split()[0]

    predictions = load_csv(
        f"lstm_{days}day_predictions.csv"
    )

    show_prediction_chart(
        predictions,
        f"LSTM: {horizon} Historical Test Predictions"
    )


# ==========================================================
# PAGE 6: TUNED LSTM ANALYSIS
# ==========================================================

elif page == "⚙️ Tuned LSTM Analysis":

    st.title("⚙️ Hyperparameter-Tuned LSTM Analysis")
    show_disclaimer()

    st.write("""
    The tuned LSTM was optimized using GridSearchCV with
    time-series cross-validation and fold-specific scaling.
    """)

    tuned_results = load_csv("tuned_lstm_evaluation.csv")

    if not tuned_results.empty:

        st.subheader("Tuned Model Evaluation")
        st.dataframe(tuned_results, use_container_width=True)

    else:
        st.warning("Tuned LSTM evaluation report not found.")

    predictions = load_csv("tuned_lstm_1day_predictions.csv")

    show_prediction_chart(
        predictions,
        "Tuned LSTM: 1-Day Historical Test Predictions"
    )

    history = load_csv("tuned_lstm_training_history.csv")

    if not history.empty:

        if {"loss", "val_loss"}.issubset(history.columns):

            st.subheader("Training and Validation Learning Curve")

            fig = go.Figure()

            fig.add_trace(go.Scatter(
                y=history["loss"],
                mode="lines",
                name="Training Loss"
            ))

            fig.add_trace(go.Scatter(
                y=history["val_loss"],
                mode="lines",
                name="Validation Loss"
            ))

            fig.update_layout(
                title="Tuned LSTM Learning Curve",
                xaxis_title="Epoch",
                yaxis_title="Loss",
                template="plotly_white"
            )

            st.plotly_chart(fig, use_container_width=True)

        else:
            st.warning("Learning history columns are not as expected.")


# ==========================================================
# PAGE 7: MODEL EVALUATION
# ==========================================================

elif page == "🏆 Model Evaluation":

    st.title("🏆 Model Performance Comparison")
    show_disclaimer()

    if evaluation.empty:

        st.error("Model evaluation results could not be loaded.")

    else:

        st.subheader("Complete Model Evaluation Results")
        st.dataframe(evaluation, use_container_width=True)

        metric_options = ["MAE", "RMSE", "MAPE", "R2"]

        available_metrics = [
            metric for metric in metric_options
            if metric in evaluation.columns
        ]

        if available_metrics:

            selected_metric = st.selectbox(
                "Choose evaluation metric",
                available_metrics
            )

            if {"Model", "Horizon"}.issubset(evaluation.columns):

                fig = px.bar(
                    evaluation,
                    x="Horizon",
                    y=selected_metric,
                    color="Model",
                    barmode="group",
                    title=f"Model Comparison - {selected_metric}",
                    template="plotly_white"
                )

                st.plotly_chart(fig, use_container_width=True)

        st.subheader("Understanding the Evaluation Metrics")

        st.markdown("""
        - **MAE:** Average absolute prediction error.
        - **RMSE:** Penalizes larger prediction errors.
        - **MAPE:** Average percentage prediction error.
        - **R²:** Measures the proportion of variance explained by a model.

        The persistence baseline predicts the next closing price using
        the most recently observed closing price. Deep learning models
        should be compared against this simple benchmark.
        """)


# ==========================================================
# FOOTER
# ==========================================================

st.divider()

st.markdown("""
<div style="
    text-align:center;
    color:#777;
    font-size:12px;
    padding:10px;
">
    TESLA AI | STOCK PRICE PREDICTION SYSTEM<br>
    Built with Python, Streamlit, Plotly and Deep Learning
</div>
""", unsafe_allow_html=True)
