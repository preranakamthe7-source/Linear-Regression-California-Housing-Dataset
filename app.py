"""
Streamlit GUI - California Housing Price Predictor (Linear Regression)
======================================================================
Beginner-friendly interactive web interface for predicting median house
values in California, viewing evaluation metrics, and exploring EDA and
model performance visualizations.

Run with:
    streamlit run app.py
"""

from pathlib import Path
import json
import pandas as pd
import streamlit as st

from linear_regression import (
    COEFFICIENTS_PATH,
    CURRENCY_INR,
    CURRENCY_OPTIONS,
    CURRENCY_USD,
    DATASET_CSV_PATH,
    DEFAULT_USD_TO_INR_RATE,
    FEATURE_INFO,
    FEATURE_NAMES,
    GRAPHS_DIR,
    METRICS_PATH,
    MODEL_PATH,
    SUMMARY_PATH,
    TARGET_NAME,
    TARGET_SCALE_USD,
    convert_prediction_currency,
    fetch_live_usd_to_inr_rate,
    format_inr,
    format_usd,
    load_dataset,
    load_saved_model,
    predict_house_value,
    validate_exchange_rate,
)

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="California Housing Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle modern styling
st.markdown(
    """
    <style>
    .hero-card {
        background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 1.25rem;
    }
    .hero-card h1 {
        color: white;
        margin: 0 0 0.4rem 0;
        font-size: 2rem;
    }
    .hero-card p {
        color: #DBEAFE;
        margin: 0;
        font-size: 1rem;
    }
    .prediction-box {
        background: #EFF6FF;
        border-left: 6px solid #2563EB;
        border-radius: 10px;
        padding: 1.25rem 1.5rem;
        margin-top: 1rem;
    }
    .prediction-value {
        font-size: 2.3rem;
        font-weight: 800;
        color: #1E3A8A;
        margin: 0.25rem 0;
    }
    .disclaimer-note {
        font-size: 0.9rem;
        color: #475569;
        margin-top: 0.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Preset example scenarios so students can test realistic neighborhoods quickly
PRESETS = {
    "Custom / Average California": {name: FEATURE_INFO[name]["default"] for name in FEATURE_NAMES},
    "Coastal High-Income (Bay Area style)": {
        "MedInc": 8.5,
        "HouseAge": 25.0,
        "AveRooms": 6.8,
        "AveBedrms": 1.05,
        "Population": 950.0,
        "AveOccup": 2.6,
        "Latitude": 37.75,
        "Longitude": -122.42,
    },
    "Inland Affordable (Central Valley style)": {
        "MedInc": 2.6,
        "HouseAge": 22.0,
        "AveRooms": 5.0,
        "AveBedrms": 1.1,
        "Population": 1650.0,
        "AveOccup": 3.4,
        "Latitude": 36.74,
        "Longitude": -119.79,
    },
    "Southern CA Suburban (LA/OC style)": {
        "MedInc": 5.2,
        "HouseAge": 30.0,
        "AveRooms": 5.8,
        "AveBedrms": 1.08,
        "Population": 1200.0,
        "AveOccup": 2.9,
        "Latitude": 33.85,
        "Longitude": -118.15,
    },
}

EDA_GRAPHS = [
    (
        "01_target_distribution.png",
        "1. Distribution of Median House Values",
        "Shows how California median house values are spread across block groups. Notice the spike at 5.0 ($500,000), because the original census dataset caps values above $500,000.",
    ),
    (
        "02_correlation_heatmap.png",
        "2. Feature Correlation Heatmap",
        "Displays linear relationships between every pair of variables from -1 to +1. Median Income (MedInc) has the strongest positive correlation with Median House Value.",
    ),
    (
        "03_medinc_vs_medhouseval.png",
        "3. Median Income vs Median House Value",
        "Demonstrates a clear upward linear trend: areas with higher household income generally have higher median house values.",
    ),
    (
        "04_houseage_vs_medhouseval.png",
        "4. House Age vs Median House Value",
        "Shows that house age alone has a weak linear relationship with price — older homes in prime coastal cities can still be very expensive.",
    ),
    (
        "05_geographic_distribution.png",
        "5. Geographic Distribution of Housing Values",
        "Plots latitude and longitude like a map of California. Coastal regions (San Francisco Bay Area, Los Angeles, San Diego) show the highest house values.",
    ),
]

PERF_GRAPHS = [
    (
        "06_actual_vs_predicted.png",
        "6. Actual vs Predicted House Values",
        "Compares real test-set house values against model predictions. Points closer to the red dashed diagonal line represent more accurate predictions.",
    ),
    (
        "07_residual_distribution.png",
        "7. Residual Distribution Plot",
        "Plots prediction errors (Actual minus Predicted). Errors centered near zero indicate an unbiased model overall, though extreme prices create slight tails.",
    ),
    (
        "08_residuals_vs_predicted.png",
        "8. Residuals vs Predicted Values",
        "Checks whether errors stay evenly spread across predicted prices. Diagonal bands at the top reflect the $500,000 cap in the dataset.",
    ),
    (
        "09_regression_prediction_viz.png",
        "9. Regression Prediction Visualization",
        "Left: Side-by-side comparison for the first 25 test records. Right: Actual vs predicted values plotted against Median Income showing the overall linear trend.",
    ),
]


# ---------------------------------------------------------------------------
# Cached Data & Artifact Loaders
# ---------------------------------------------------------------------------
@st.cache_resource
def get_model_and_metrics():
    return load_saved_model()


@st.cache_data
def get_coefficients() -> pd.DataFrame | None:
    if COEFFICIENTS_PATH.exists():
        return pd.read_csv(COEFFICIENTS_PATH)
    return None


@st.cache_data
def get_summary() -> dict | None:
    if SUMMARY_PATH.exists():
        with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


@st.cache_data
def get_dataset() -> pd.DataFrame:
    if DATASET_CSV_PATH.exists():
        return pd.read_csv(DATASET_CSV_PATH)
    return load_dataset(save_csv=False)


def render_graph(filename: str, title: str, caption: str) -> None:
    graph_path = GRAPHS_DIR / filename
    st.subheader(title)
    if graph_path.exists():
        st.image(str(graph_path), width="stretch")
        st.caption(caption)
    else:
        st.warning(f"Graph `{filename}` not found. Run `python train_model.py` to generate it.")


# ---------------------------------------------------------------------------
# Load Trained Model
# ---------------------------------------------------------------------------
if not MODEL_PATH.exists() or not METRICS_PATH.exists():
    st.markdown(
        """
        <div class="hero-card">
            <h1>🏠 California Housing Price Predictor</h1>
            <p>Linear Regression Machine Learning Project</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.error(
        "Trained model artifacts were not found in `outputs/`.\n\n"
        "Please run the training script first in your VS Code terminal:\n"
        "```powershell\npython train_model.py\n```\n"
        "Then refresh this page."
    )
    st.stop()

model, metrics = get_model_and_metrics()
coef_df = get_coefficients()
summary = get_summary()

# ---------------------------------------------------------------------------
# Session State Defaults (preserves prediction when switching currency/rate)
# ---------------------------------------------------------------------------
if "selected_currency" not in st.session_state:
    st.session_state["selected_currency"] = CURRENCY_INR
if "usd_to_inr_rate" not in st.session_state:
    st.session_state["usd_to_inr_rate"] = DEFAULT_USD_TO_INR_RATE
if "rate_source" not in st.session_state:
    st.session_state["rate_source"] = "Manual / Illustrative default (not a live rate)"
if "rate_feedback" not in st.session_state:
    st.session_state["rate_feedback"] = None
if "last_prediction" not in st.session_state:
    st.session_state["last_prediction"] = None


def handle_fetch_live_rate() -> None:
    """Callback to fetch optional live USD->INR exchange rate safely."""
    try:
        live_rate, source, updated_utc = fetch_live_usd_to_inr_rate(timeout=5.0)
        st.session_state["usd_to_inr_rate"] = round(live_rate, 4)
        st.session_state["rate_source"] = f"Live API ({source}) • Updated: {updated_utc}"
        st.session_state["rate_feedback"] = (
            "success",
            f"Fetched live rate: 1 USD = ₹{live_rate:.4f} (from {source}).",
        )
    except RuntimeError as err:
        st.session_state["rate_feedback"] = ("warning", str(err))


def handle_reset_rate() -> None:
    """Callback to reset exchange rate back to illustrative default (₹90/USD)."""
    st.session_state["usd_to_inr_rate"] = DEFAULT_USD_TO_INR_RATE
    st.session_state["rate_source"] = "Manual / Illustrative default (not a live rate)"
    st.session_state["rate_feedback"] = (
        "info",
        f"Exchange rate reset to illustrative default: 1 USD = ₹{DEFAULT_USD_TO_INR_RATE:.2f}.",
    )


def on_manual_rate_change() -> None:
    """Update rate source label when user edits the exchange rate manually."""
    st.session_state["rate_source"] = "Manual user-configured rate (not a live rate)"
    st.session_state["rate_feedback"] = None


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 💱 Currency Settings")
    st.selectbox(
        "Display Currency",
        options=CURRENCY_OPTIONS,
        key="selected_currency",
        help="Changes the displayed prediction immediately without retraining the model.",
    )
    st.number_input(
        "USD to INR Exchange Rate (₹ per $1)",
        min_value=0.01,
        max_value=500.0,
        step=0.5,
        format="%.2f",
        key="usd_to_inr_rate",
        on_change=on_manual_rate_change,
        help="Illustrative default is ₹90.00 per USD. Update manually or try fetching a live rate below.",
    )
    btn_c1, btn_c2 = st.columns(2)
    with btn_c1:
        st.button(
            "Fetch Live Rate",
            on_click=handle_fetch_live_rate,
            width="stretch",
            help="Optional: queries open.er-api.com. Falls back to manual rate if unavailable.",
        )
    with btn_c2:
        st.button(
            "Reset ₹90",
            on_click=handle_reset_rate,
            width="stretch",
            help="Reset exchange rate back to the ₹90 illustrative default.",
        )

    st.caption(f"Rate source: {st.session_state['rate_source']}")
    if st.session_state["rate_feedback"]:
        fb_kind, fb_msg = st.session_state["rate_feedback"]
        if fb_kind == "success":
            st.success(fb_msg)
        elif fb_kind == "warning":
            st.warning(fb_msg)
        else:
            st.info(fb_msg)

    st.divider()
    st.markdown("## 🏠 Project Overview")
    st.write(
        "This app uses a **Multiple Linear Regression** model trained on the "
        "**California Housing Dataset** (20,640 block groups) to estimate median "
        "house values from 8 numeric features."
    )
    st.divider()
    st.markdown("### 📊 Quick Model Stats")
    st.caption("Original dataset scale ($100,000 units)")
    st.metric("Test R² Score", f"{metrics['r2_score']:.4f}")
    st.metric("Test RMSE", f"{metrics['rmse']:.4f} ({format_usd(metrics['rmse_usd'])})")
    st.metric("Test MAE", f"{metrics['mae']:.4f} ({format_usd(metrics['mae_usd'])})")
    st.caption(
        f"Train/Test split: 80% / 20% "
        f"({metrics['train_samples']:,} train / {metrics['test_samples']:,} test)"
    )
    st.divider()
    st.caption("Academic Project • Linear Regression\nTarget Unit: $100,000 (USD)")

# ---------------------------------------------------------------------------
# Main Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-card">
        <h1>🏠 California Housing Price Predictor</h1>
        <p>Predict estimated median California house values using Scikit-learn Linear Regression, explore dataset insights, and inspect model evaluation graphs.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_predict, tab_metrics, tab_graphs, tab_data = st.tabs(
    [
        "🔮 Predict House Value",
        "📈 Model Evaluation",
        "🖼️ Graphs & EDA",
        "🗂️ Dataset Explorer",
    ]
)

# ---------------------------------------------------------------------------
# Tab 1: Predict House Value
# ---------------------------------------------------------------------------
with tab_predict:
    active_currency = st.session_state["selected_currency"]
    try:
        active_rate = validate_exchange_rate(st.session_state["usd_to_inr_rate"])
        rate_valid = True
    except ValueError as rate_err:
        active_rate = DEFAULT_USD_TO_INR_RATE
        rate_valid = False
        st.error(f"Invalid exchange rate in settings: {rate_err}. Falling back to ₹{DEFAULT_USD_TO_INR_RATE:.2f}.")

    st.subheader("Enter Housing Features")
    st.write(
        "Adjust the 8 input values below (or pick a sample neighborhood preset) "
        "and click **Predict House Value**. Switch currency (**INR / USD**) or "
        "adjust the exchange rate anytime in the **left sidebar** — the displayed "
        "price updates immediately without retraining the model."
    )

    info_c1, info_c2, info_c3 = st.columns(3)
    info_c1.info(f"**Selected Currency:** {active_currency}")
    info_c2.info(f"**Applied Rate:** 1 USD = ₹{active_rate:,.2f}")
    info_c3.info("**Model Target Scale:** $100,000 (USD)")

    preset_name = st.selectbox(
        "Choose a sample preset (optional):",
        options=list(PRESETS.keys()),
        index=0,
    )
    preset_values = PRESETS[preset_name]

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        input_values = {}

        left_features = FEATURE_NAMES[:4]
        right_features = FEATURE_NAMES[4:]

        with col1:
            for name in left_features:
                info = FEATURE_INFO[name]
                input_values[name] = st.number_input(
                    label=f"{info['label']} ({name})",
                    min_value=float(info["min"]),
                    max_value=float(info["max"]),
                    value=float(preset_values[name]),
                    step=float(info["step"]),
                    format="%.2f",
                    help=f"{info['description']} Unit: {info['unit']}.",
                    key=f"input_{preset_name}_{name}",
                )

        with col2:
            for name in right_features:
                info = FEATURE_INFO[name]
                input_values[name] = st.number_input(
                    label=f"{info['label']} ({name})",
                    min_value=float(info["min"]),
                    max_value=float(info["max"]),
                    value=float(preset_values[name]),
                    step=float(info["step"]),
                    format="%.2f",
                    help=f"{info['description']} Unit: {info['unit']}.",
                    key=f"input_{preset_name}_{name}",
                )

        submitted = st.form_submit_button("Predict House Value", type="primary", width="stretch")

    if submitted:
        try:
            st.session_state["last_prediction"] = predict_house_value(model, input_values)
        except ValueError as err:
            st.error(f"Input Validation Error: {err}")
        except Exception as err:
            st.error(f"An unexpected error occurred while predicting: {err}")

    # Render saved prediction dynamically whenever currency or exchange rate changes
    if st.session_state["last_prediction"] is not None:
        result = st.session_state["last_prediction"]
        converted = convert_prediction_currency(
            predicted_units=result["predicted_units"],
            usd_to_inr_rate=active_rate,
            clamp_negative=True,
        )

        if active_currency == CURRENCY_INR:
            headline_label = "ESTIMATED MEDIAN HOUSE VALUE (INR)"
            headline_value = converted["inr_formatted"]
            headline_sub = (
                f"{converted['inr_lakhs_formatted']} &nbsp;•&nbsp; "
                f"{converted['inr_crore_formatted']}"
            )
            short_currency = "INR (₹)"
        else:
            headline_label = "ESTIMATED MEDIAN HOUSE VALUE (USD)"
            headline_value = converted["usd_formatted"]
            headline_sub = f"Exact USD value: {converted['usd_formatted_exact']}"
            short_currency = "USD ($)"

        st.markdown(
            f"""
            <div class="prediction-box">
                <div style="font-size:0.9rem; font-weight:700; letter-spacing:0.04em; color:#334155;">
                    {headline_label}
                </div>
                <div class="prediction-value">
                    {headline_value}
                </div>
                <div style="font-size:1.05rem; font-weight:600; color:#1E40AF; margin-bottom:0.45rem;">
                    {headline_sub}
                </div>
                <div style="font-size:0.92rem; color:#1E293B;">
                    Original model prediction: <strong>{result['predicted_units']:.4f}</strong>
                    (in dataset units of $100,000 USD) &nbsp;|&nbsp;
                    Rate: <strong>1 USD = ₹{converted['usd_to_inr_rate']:,.2f}</strong>
                </div>
                <div class="disclaimer-note">
                    <strong>Disclaimer:</strong> Currency conversion is applied <em>after</em>
                    prediction without modifying or retraining the Linear Regression model.
                    This is an estimated value based on historical 1990 California census data —
                    <strong>not</strong> a guaranteed real-world market price.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### Prediction Breakdown Dashboard")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "USD Equivalent",
            converted["usd_formatted"],
            f"Model output: {result['predicted_units']:.4f} × $100k",
            delta_color="off",
        )
        m2.metric(
            "INR Equivalent",
            converted["inr_formatted"],
            f"{converted['inr_lakhs_formatted']} | {converted['inr_crore_formatted']}",
            delta_color="off",
        )
        m3.metric(
            "Selected Currency",
            short_currency,
            "Dynamic display (no retraining)",
            delta_color="off",
        )
        m4.metric(
            "Applied Exchange Rate",
            f"₹{converted['usd_to_inr_rate']:,.2f} / $1",
            "Live API" if st.session_state["rate_source"].startswith("Live") else "Manual / Illustrative",
            delta_color="off",
        )

        st.caption(f"Exchange rate source: {st.session_state['rate_source']}")

        for warning in result["warnings"]:
            st.warning(warning)

        with st.expander("See how the model calculated this estimate (Step-by-step equation)"):
            st.write(
                "Linear Regression calculates the raw prediction in **original dataset units ($100,000 USD)** first:\n\n"
                "`Prediction = Intercept + (Coef_1 × Feature_1) + ... + (Coef_8 × Feature_8)`\n\n"
                f"Then USD and INR are calculated using `1 USD = ₹{converted['usd_to_inr_rate']:,.2f}`."
            )
            intercept_usd = result["intercept"] * TARGET_SCALE_USD
            rows = [
                {
                    "Component": "Intercept (b0)",
                    "Input Value": 1.0,
                    "Coefficient": result["intercept"],
                    "Contribution ($100k)": result["intercept"],
                    "Contribution (USD)": intercept_usd,
                    "Contribution (INR)": intercept_usd * converted["usd_to_inr_rate"],
                }
            ]
            for name in FEATURE_NAMES:
                contrib = result["contributions"][name]
                contrib_usd = contrib * TARGET_SCALE_USD
                rows.append(
                    {
                        "Component": f"{FEATURE_INFO[name]['label']} ({name})",
                        "Input Value": result["inputs"][name],
                        "Coefficient": metrics["coefficients"][name],
                        "Contribution ($100k)": contrib,
                        "Contribution (USD)": contrib_usd,
                        "Contribution (INR)": contrib_usd * converted["usd_to_inr_rate"],
                    }
                )
            breakdown_df = pd.DataFrame(rows)
            st.dataframe(
                breakdown_df.style.format(
                    {
                        "Input Value": "{:.3f}",
                        "Coefficient": "{:.5f}",
                        "Contribution ($100k)": "{:+.4f}",
                        "Contribution (USD)": lambda v: format_usd(v, show_decimals=True),
                        "Contribution (INR)": format_inr,
                    }
                ),
                width="stretch",
                hide_index=True,
            )

# ---------------------------------------------------------------------------
# Tab 2: Model Evaluation
# ---------------------------------------------------------------------------
with tab_metrics:
    st.subheader("Model Evaluation Metrics (Test Set)")
    st.write(
        "The model was evaluated on **20% unseen test data** "
        f"({metrics['test_samples']:,} records) using `random_state={metrics['random_state']}`. "
        "All metrics below are reported in the **original California Housing target scale "
        "(units of $100,000 USD)** and are not affected by the selected display currency."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "MAE (Mean Absolute Error)",
        f"{metrics['mae']:.4f}",
        f"≈ ${metrics['mae_usd']:,.0f}",
        delta_color="off",
    )
    c2.metric(
        "MSE (Mean Squared Error)",
        f"{metrics['mse']:.4f}",
        "Squared units",
        delta_color="off",
    )
    c3.metric(
        "RMSE (Root MSE)",
        f"{metrics['rmse']:.4f}",
        f"≈ ${metrics['rmse_usd']:,.0f}",
        delta_color="off",
    )
    c4.metric(
        "R² Score (Test)",
        f"{metrics['r2_score']:.4f}",
        f"Train R²: {metrics['train_r2_score']:.4f}",
        delta_color="off",
    )

    st.info(
        f"**How to interpret these results:**\n"
        f"- **R² = {metrics['r2_score']:.4f}** means the Linear Regression model explains "
        f"**{metrics['r2_score'] * 100:.2f}%** of the variance in median house values.\n"
        f"- **MAE = ${metrics['mae_usd']:,.0f}** is the average absolute difference between predicted and actual prices.\n"
        f"- **RMSE = ${metrics['rmse_usd']:,.0f}** penalizes larger errors more heavily than MAE.\n"
        f"- Because **Train R² ({metrics['train_r2_score']:.4f})** and **Test R² ({metrics['r2_score']:.4f})** "
        "are nearly identical, the model does **not** suffer from overfitting."
    )

    st.subheader("Learned Model Equation Parameters")
    st.write(f"**Intercept (`b0`):** `{metrics['intercept']:.6f}`")
    if coef_df is not None:
        left_c, right_c = st.columns([1.2, 1])
        with left_c:
            st.dataframe(
                coef_df.style.format(
                    {
                        "Coefficient": "{:+.6f}",
                        "USD_Impact_Per_Unit": "${:+,.2f}",
                    }
                ),
                width="stretch",
                hide_index=True,
            )
        with right_c:
            chart_df = coef_df.set_index("Feature")[["Coefficient"]]
            st.bar_chart(chart_df, horizontal=True)
            st.caption(
                "Note: Raw coefficients depend on each feature's unit scale "
                "(e.g., AveBedrms ranges ~1 while Population ranges ~1,400)."
            )

# ---------------------------------------------------------------------------
# Tab 3: Graphs & EDA
# ---------------------------------------------------------------------------
with tab_graphs:
    st.subheader("Generated Visualizations")
    view_option = st.radio(
        "Select visualization group:",
        ["Exploratory Data Analysis (5 Graphs)", "Model Performance (4 Graphs)", "All Graphs"],
        horizontal=True,
    )

    if view_option in ("Exploratory Data Analysis (5 Graphs)", "All Graphs"):
        st.markdown("### Exploratory Data Analysis (EDA)")
        for fname, title, caption in EDA_GRAPHS:
            render_graph(fname, title, caption)
            st.divider()

    if view_option in ("Model Performance (4 Graphs)", "All Graphs"):
        st.markdown("### Model Performance Visualizations")
        for fname, title, caption in PERF_GRAPHS:
            render_graph(fname, title, caption)
            st.divider()

# ---------------------------------------------------------------------------
# Tab 4: Dataset Explorer
# ---------------------------------------------------------------------------
with tab_data:
    st.subheader("California Housing Dataset Explorer")
    try:
        df = get_dataset()
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Total Rows", f"{df.shape[0]:,}")
        s2.metric("Total Columns", f"{df.shape[1]}")
        s3.metric("Missing Values", f"{int(df.isnull().sum().sum())}")
        s4.metric("Duplicate Rows", f"{int(df.duplicated().sum())}")

        st.markdown("#### Feature Descriptions")
        desc_rows = [
            {
                "Feature": name,
                "Display Name": FEATURE_INFO[name]["label"],
                "Unit / Scale": FEATURE_INFO[name]["unit"],
                "Description": FEATURE_INFO[name]["description"],
            }
            for name in FEATURE_NAMES
        ]
        desc_rows.append(
            {
                "Feature": TARGET_NAME,
                "Display Name": "Median House Value (Target)",
                "Unit / Scale": "in $100,000s (e.g., 2.5 = $250,000)",
                "Description": "Median house value for California districts (capped at 5.00001).",
            }
        )
        st.dataframe(pd.DataFrame(desc_rows), width="stretch", hide_index=True)

        st.markdown("#### First 10 Records")
        st.dataframe(df.head(10), width="stretch")

        st.markdown("#### Statistical Summary")
        st.dataframe(df.describe().round(4), width="stretch")
    except Exception as err:
        st.error(f"Could not load dataset for display: {err}")
