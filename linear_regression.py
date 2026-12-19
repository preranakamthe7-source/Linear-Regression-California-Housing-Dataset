"""
Linear Regression - California Housing Dataset
==============================================
Core Machine Learning module containing helper functions for:
1. Loading the California Housing dataset from scikit-learn
2. Data preprocessing and inspection
3. Exploratory Data Analysis (EDA) visualizations
4. Training a Linear Regression model
5. Evaluating model performance (MAE, MSE, RMSE, R^2)
6. Model performance visualizations
7. Validated house price prediction (CLI & GUI reusable)

Note: The target variable `MedHouseVal` is measured in units of $100,000.
For example, a value of 2.5 represents an estimated median house value of $250,000.
"""

from pathlib import Path
import json
import sys
import urllib.request
import urllib.error
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Use a non-interactive backend so saving plots works reliably everywhere
matplotlib.use("Agg")

# ---------------------------------------------------------------------------
# Project Paths & Constants
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "outputs"
GRAPHS_DIR = OUTPUT_DIR / "graphs"
SCREENSHOTS_DIR = PROJECT_DIR / "screenshots"

DATASET_CSV_PATH = DATA_DIR / "california_housing.csv"
MODEL_PATH = OUTPUT_DIR / "linear_regression_model.joblib"
METRICS_PATH = OUTPUT_DIR / "model_metrics.json"
COEFFICIENTS_PATH = OUTPUT_DIR / "model_coefficients.csv"
SUMMARY_PATH = OUTPUT_DIR / "dataset_summary.json"

TARGET_NAME = "MedHouseVal"
TARGET_SCALE_USD = 100_000  # Dataset target is expressed in $100,000 units
CURRENCY_INR = "INR – Indian Rupee (₹)"
CURRENCY_USD = "USD – United States Dollar ($)"
CURRENCY_OPTIONS = [CURRENCY_INR, CURRENCY_USD]
DEFAULT_USD_TO_INR_RATE = 90.0  # Illustrative default only (not a live rate)
RANDOM_STATE = 42
TEST_SIZE = 0.20

FEATURE_NAMES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]

# Metadata used for input validation, CLI prompts, and Streamlit UI labels
FEATURE_INFO = {
    "MedInc": {
        "label": "Median Income",
        "unit": "in $10,000s (e.g., 3.5 = $35,000/yr)",
        "min": 0.1,
        "max": 20.0,
        "default": 3.87,
        "step": 0.1,
        "description": "Median income of households in the block group (tens of thousands of USD).",
    },
    "HouseAge": {
        "label": "House Age",
        "unit": "years",
        "min": 1.0,
        "max": 100.0,
        "default": 28.0,
        "step": 1.0,
        "description": "Median age of houses within the block group.",
    },
    "AveRooms": {
        "label": "Average Rooms",
        "unit": "rooms per household",
        "min": 0.5,
        "max": 150.0,
        "default": 5.43,
        "step": 0.1,
        "description": "Average total number of rooms per household.",
    },
    "AveBedrms": {
        "label": "Average Bedrooms",
        "unit": "bedrooms per household",
        "min": 0.1,
        "max": 50.0,
        "default": 1.10,
        "step": 0.1,
        "description": "Average number of bedrooms per household.",
    },
    "Population": {
        "label": "Population",
        "unit": "people",
        "min": 1.0,
        "max": 50000.0,
        "default": 1425.0,
        "step": 10.0,
        "description": "Total population residing in the block group.",
    },
    "AveOccup": {
        "label": "Average Occupancy",
        "unit": "people per household",
        "min": 0.5,
        "max": 100.0,
        "default": 3.07,
        "step": 0.1,
        "description": "Average number of household members per home.",
    },
    "Latitude": {
        "label": "Latitude",
        "unit": "degrees North (CA: 32.5 to 42.0)",
        "min": 32.0,
        "max": 42.5,
        "default": 35.63,
        "step": 0.05,
        "description": "North-south geographic coordinate of the block group in California.",
    },
    "Longitude": {
        "label": "Longitude",
        "unit": "degrees East/West (CA: -124.3 to -114.3)",
        "min": -125.0,
        "max": -113.5,
        "default": -119.57,
        "step": 0.05,
        "description": "East-west geographic coordinate of the block group in California.",
    },
}

# Configure clean, consistent plot styling
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 150,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "font.size": 10,
    }
)


def ensure_directories() -> None:
    """Create project output directories if they do not exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Load Dataset
# ---------------------------------------------------------------------------
def load_dataset(save_csv: bool = True) -> pd.DataFrame:
    """
    Load the California Housing dataset using scikit-learn's fetch_california_housing.

    Returns a Pandas DataFrame containing all 8 input features plus the target
    column `MedHouseVal`. Falls back to a previously saved CSV copy only if the
    online download fails and a local copy already exists.
    """
    ensure_directories()
    try:
        california = fetch_california_housing(as_frame=True)
        df = pd.concat(
            [california.data, california.target.rename(TARGET_NAME)],
            axis=1,
        )
        if save_csv:
            df.to_csv(DATASET_CSV_PATH, index=False)
        return df
    except Exception as exc:
        if DATASET_CSV_PATH.exists():
            print(
                f"[Warning] Could not fetch dataset online ({exc}). "
                f"Loading local cached copy from {DATASET_CSV_PATH}."
            )
            return pd.read_csv(DATASET_CSV_PATH)
        raise RuntimeError(
            "Failed to download the California Housing dataset from scikit-learn. "
            "Please check your internet connection and try again.\n"
            f"Original error: {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# 2. Data Preprocessing & Inspection
# ---------------------------------------------------------------------------
def inspect_dataset(df: pd.DataFrame, verbose: bool = True) -> dict:
    """
    Inspect the dataset: shape, columns, data types, missing values, duplicates,
    and descriptive statistics.
    """
    missing_values = df.isnull().sum().to_dict()
    total_missing = int(df.isnull().sum().sum())
    duplicate_count = int(df.duplicated().sum())
    describe_df = df.describe().round(4)

    summary = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "feature_count": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "target_name": TARGET_NAME,
        "missing_values": {k: int(v) for k, v in missing_values.items()},
        "total_missing": total_missing,
        "duplicate_rows": duplicate_count,
        "target_min": round(float(df[TARGET_NAME].min()), 4),
        "target_max": round(float(df[TARGET_NAME].max()), 4),
        "target_mean": round(float(df[TARGET_NAME].mean()), 4),
        "target_median": round(float(df[TARGET_NAME].median()), 4),
        "capped_at_5_count": int((df[TARGET_NAME] >= 5.0).sum()),
    }

    if verbose:
        print("\n" + "=" * 70)
        print("STEP 1: DATASET INSPECTION & PREPROCESSING")
        print("=" * 70)
        print(f"Dataset shape: {df.shape[0]} rows x {df.shape[1]} columns")
        print("\nFirst 5 records:")
        print(df.head().to_string())
        print("\nDataset info:")
        df.info()
        print("\nMissing values per column:")
        print(df.isnull().sum().to_string())
        print(f"\nTotal missing values: {total_missing}")
        print(f"Duplicate rows found: {duplicate_count}")
        print("\nStatistical summary:")
        print(describe_df.to_string())

    return summary


def preprocess_data(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
):
    """
    Separate features (X) and target (y), then split into training and test sets.
    Uses random_state=42 so results are reproducible every time the code runs.
    """
    # Drop duplicate rows only if any exist (California Housing typically has 0)
    clean_df = df.drop_duplicates().copy()

    # Check if any unexpected missing values exist
    if clean_df.isnull().sum().sum() > 0:
        clean_df = clean_df.fillna(clean_df.median(numeric_only=True))

    X = clean_df[FEATURE_NAMES]
    y = clean_df[TARGET_NAME]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# 3. Exploratory Data Analysis (EDA) Visualizations
# ---------------------------------------------------------------------------
def save_eda_graphs(df: pd.DataFrame, output_dir: Path = GRAPHS_DIR) -> list[Path]:
    """
    Generate and save 5 beginner-friendly EDA graphs to outputs/graphs/.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    # Graph 1: Distribution of Median House Values
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.histplot(df[TARGET_NAME], bins=45, kde=True, color="#2563EB", edgecolor="white", ax=ax)
    mean_val = df[TARGET_NAME].mean()
    median_val = df[TARGET_NAME].median()
    ax.axvline(mean_val, color="#DC2626", linestyle="--", linewidth=1.8, label=f"Mean: {mean_val:.2f} (${mean_val * TARGET_SCALE_USD:,.0f})")
    ax.axvline(median_val, color="#16A34A", linestyle="-.", linewidth=1.8, label=f"Median: {median_val:.2f} (${median_val * TARGET_SCALE_USD:,.0f})")
    ax.set_title("Distribution of Median House Values in California")
    ax.set_xlabel("Median House Value (in $100,000s)")
    ax.set_ylabel("Number of Block Groups")
    ax.legend()
    plt.tight_layout()
    path = output_dir / "01_target_distribution.png"
    fig.savefig(path)
    plt.close(fig)
    saved_paths.append(path)

    # Graph 2: Correlation Heatmap
    fig, ax = plt.subplots(figsize=(10, 7.5))
    corr_matrix = df.corr(numeric_only=True)
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        linewidths=0.6,
        square=True,
        cbar_kws={"shrink": 0.85, "label": "Pearson Correlation"},
        ax=ax,
    )
    ax.set_title("Feature Correlation Heatmap - California Housing Dataset")
    plt.tight_layout()
    path = output_dir / "02_correlation_heatmap.png"
    fig.savefig(path)
    plt.close(fig)
    saved_paths.append(path)

    # Graph 3: Median Income vs Median House Value
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.scatterplot(
        data=df,
        x="MedInc",
        y=TARGET_NAME,
        alpha=0.25,
        s=16,
        color="#0284C7",
        edgecolor="none",
        ax=ax,
    )
    slope, intercept = np.polyfit(df["MedInc"], df[TARGET_NAME], 1)
    x_line = np.linspace(df["MedInc"].min(), df["MedInc"].max(), 200)
    ax.plot(
        x_line,
        slope * x_line + intercept,
        color="#DC2626",
        linewidth=2.2,
        label=f"Linear Trend (y = {slope:.2f}x + {intercept:.2f})",
    )
    ax.set_title("Median Income vs Median House Value")
    ax.set_xlabel("Median Income (in $10,000s)")
    ax.set_ylabel("Median House Value (in $100,000s)")
    ax.legend()
    plt.tight_layout()
    path = output_dir / "03_medinc_vs_medhouseval.png"
    fig.savefig(path)
    plt.close(fig)
    saved_paths.append(path)

    # Graph 4: House Age vs Median House Value
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.scatter(
        df["HouseAge"],
        df[TARGET_NAME],
        alpha=0.18,
        s=14,
        color="#7C3AED",
        edgecolors="none",
        label="Individual Block Groups",
    )
    age_avg = df.groupby("HouseAge")[TARGET_NAME].median()
    ax.plot(
        age_avg.index,
        age_avg.values,
        color="#EA580C",
        linewidth=2.2,
        marker="o",
        markersize=3.5,
        label="Median Value by House Age",
    )
    ax.set_title("House Age vs Median House Value")
    ax.set_xlabel("House Age (years)")
    ax.set_ylabel("Median House Value (in $100,000s)")
    ax.legend()
    plt.tight_layout()
    path = output_dir / "04_houseage_vs_medhouseval.png"
    fig.savefig(path)
    plt.close(fig)
    saved_paths.append(path)

    # Graph 5: Geographic Distribution of Housing Values
    fig, ax = plt.subplots(figsize=(9.5, 7))
    scatter = ax.scatter(
        df["Longitude"],
        df["Latitude"],
        c=df[TARGET_NAME],
        s=np.clip(df["Population"] / 40.0, 4, 140),
        cmap="turbo",
        alpha=0.55,
        edgecolors="none",
    )
    cbar = plt.colorbar(scatter, ax=ax, shrink=0.88)
    cbar.set_label("Median House Value (in $100,000s)")
    ax.set_title("Geographic Distribution of California Housing Values\n(Marker size represents Population)")
    ax.set_xlabel("Longitude (Degrees)")
    ax.set_ylabel("Latitude (Degrees)")
    plt.tight_layout()
    path = output_dir / "05_geographic_distribution.png"
    fig.savefig(path)
    plt.close(fig)
    saved_paths.append(path)

    return saved_paths


# ---------------------------------------------------------------------------
# 4. Model Training & Evaluation
# ---------------------------------------------------------------------------
def train_linear_regression(X_train: pd.DataFrame, y_train: pd.Series) -> LinearRegression:
    """
    Initialize and train a Scikit-learn Linear Regression model using Ordinary
    Least Squares (OLS).
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def evaluate_model(
    model: LinearRegression,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[dict, np.ndarray]:
    """
    Evaluate the trained Linear Regression model on both training and test sets.
    Returns (metrics_dict, y_test_pred).
    """
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_test_pred)
    mse = mean_squared_error(y_test, y_test_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_test, y_test_pred)

    train_r2 = r2_score(y_train, y_train_pred)
    train_rmse = float(np.sqrt(mean_squared_error(y_train, y_train_pred)))

    metrics = {
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "mae": float(mae),
        "mse": float(mse),
        "rmse": float(rmse),
        "r2_score": float(r2),
        "mae_usd": float(mae * TARGET_SCALE_USD),
        "rmse_usd": float(rmse * TARGET_SCALE_USD),
        "train_r2_score": float(train_r2),
        "train_rmse": float(train_rmse),
        "intercept": float(model.intercept_),
        "coefficients": {
            feature: float(coef)
            for feature, coef in zip(FEATURE_NAMES, model.coef_)
        },
    }
    return metrics, y_test_pred


def get_coefficients_dataframe(model: LinearRegression) -> pd.DataFrame:
    """Return a readable table of model coefficients sorted by absolute impact."""
    coef_df = pd.DataFrame(
        {
            "Feature": FEATURE_NAMES,
            "Coefficient": model.coef_,
            "USD_Impact_Per_Unit": model.coef_ * TARGET_SCALE_USD,
        }
    )
    coef_df["Abs_Coefficient"] = coef_df["Coefficient"].abs()
    return coef_df.sort_values("Abs_Coefficient", ascending=False).drop(columns=["Abs_Coefficient"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 5. Model Performance Visualizations
# ---------------------------------------------------------------------------
def save_performance_graphs(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_pred: np.ndarray,
    output_dir: Path = GRAPHS_DIR,
) -> list[Path]:
    """
    Generate and save 4 model performance visualizations to outputs/graphs/.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    residuals = y_test.to_numpy() - y_pred

    # Graph 6: Actual vs Predicted House Values
    fig, ax = plt.subplots(figsize=(8.5, 6))
    ax.scatter(y_test, y_pred, alpha=0.3, s=16, color="#2563EB", edgecolors="none", label="Test Predictions")
    min_lim = min(float(y_test.min()), float(y_pred.min()))
    max_lim = max(float(y_test.max()), float(y_pred.max()))
    ax.plot([min_lim, max_lim], [min_lim, max_lim], color="#DC2626", linestyle="--", linewidth=2, label="Ideal Fit (Actual = Predicted)")
    r2 = r2_score(y_test, y_pred)
    ax.text(
        0.04,
        0.92,
        f"R² Score = {r2:.4f}",
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#CBD5E1"),
    )
    ax.set_title("Actual vs Predicted Median House Values")
    ax.set_xlabel("Actual Median House Value (in $100,000s)")
    ax.set_ylabel("Predicted Median House Value (in $100,000s)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    path = output_dir / "06_actual_vs_predicted.png"
    fig.savefig(path)
    plt.close(fig)
    saved_paths.append(path)

    # Graph 7: Residual Distribution Plot
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.histplot(residuals, bins=50, kde=True, color="#059669", edgecolor="white", ax=ax)
    res_mean = float(np.mean(residuals))
    res_std = float(np.std(residuals))
    ax.axvline(0.0, color="#111827", linestyle="-", linewidth=1.6, label="Zero Error")
    ax.axvline(res_mean, color="#DC2626", linestyle="--", linewidth=1.8, label=f"Mean Residual: {res_mean:.4f}")
    ax.text(
        0.03,
        0.90,
        f"Std Dev = {res_std:.4f}\n(${res_std * TARGET_SCALE_USD:,.0f})",
        transform=ax.transAxes,
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#CBD5E1"),
    )
    ax.set_title("Residual Distribution Plot (Actual - Predicted)")
    ax.set_xlabel("Prediction Error / Residual (in $100,000s)")
    ax.set_ylabel("Frequency")
    ax.legend()
    plt.tight_layout()
    path = output_dir / "07_residual_distribution.png"
    fig.savefig(path)
    plt.close(fig)
    saved_paths.append(path)

    # Graph 8: Residuals vs Predicted Values
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.scatter(y_pred, residuals, alpha=0.28, s=16, color="#D97706", edgecolors="none")
    ax.axhline(0.0, color="#DC2626", linestyle="--", linewidth=2, label="Zero Residual Baseline")
    ax.set_title("Residuals vs Predicted House Values")
    ax.set_xlabel("Predicted Median House Value (in $100,000s)")
    ax.set_ylabel("Residual (Actual - Predicted)")
    ax.legend()
    plt.tight_layout()
    path = output_dir / "08_residuals_vs_predicted.png"
    fig.savefig(path)
    plt.close(fig)
    saved_paths.append(path)

    # Graph 9: Regression Prediction Visualization (2-panel: Sample Comparison + Trend vs MedInc)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.5))

    # Left panel: First 25 test records actual vs predicted bar comparison
    n_samples = 25
    indices = np.arange(n_samples)
    width = 0.38
    ax1.bar(indices - width / 2, y_test.to_numpy()[:n_samples], width=width, color="#2563EB", label="Actual")
    ax1.bar(indices + width / 2, y_pred[:n_samples], width=width, color="#F97316", label="Predicted")
    ax1.set_title("Actual vs Predicted (First 25 Test Samples)")
    ax1.set_xlabel("Test Sample Index")
    ax1.set_ylabel("Median House Value ($100,000s)")
    ax1.legend()

    # Right panel: Predictions plotted over Median Income (most influential feature)
    medinc_test = X_test["MedInc"].to_numpy()
    ax2.scatter(medinc_test, y_test.to_numpy(), alpha=0.22, s=14, color="#2563EB", edgecolors="none", label="Actual Values")
    ax2.scatter(medinc_test, y_pred, alpha=0.22, s=14, color="#F97316", edgecolors="none", label="Model Predictions")
    # Smooth regression line of predictions vs MedInc
    slope, intercept = np.polyfit(medinc_test, y_pred, 1)
    x_line = np.linspace(medinc_test.min(), medinc_test.max(), 200)
    ax2.plot(x_line, slope * x_line + intercept, color="#DC2626", linewidth=2.2, label="Trend of Predictions")
    ax2.set_title("Regression Predictions vs Median Income")
    ax2.set_xlabel("Median Income (in $10,000s)")
    ax2.set_ylabel("Median House Value ($100,000s)")
    ax2.legend()

    plt.suptitle("Linear Regression Prediction Visualization", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = output_dir / "09_regression_prediction_viz.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(path)

    return saved_paths


# ---------------------------------------------------------------------------
# 6. Validation & House Price Prediction
# ---------------------------------------------------------------------------
def validate_feature_inputs(feature_values: dict) -> tuple[dict, list[str]]:
    """
    Validate user-supplied feature dictionary for type, missing keys, NaN/Inf,
    and realistic numeric ranges. Returns (cleaned_dict, warnings_list).
    Raises ValueError on invalid input.
    """
    cleaned = {}
    warnings = []

    for name in FEATURE_NAMES:
        if name not in feature_values:
            raise ValueError(f"Missing required feature: {name}")
        raw_val = feature_values[name]
        try:
            val = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"'{name}' must be a valid number, got: {raw_val!r}") from exc

        if not np.isfinite(val):
            raise ValueError(f"'{name}' must be a finite number (not NaN or Infinity).")

        info = FEATURE_INFO[name]
        if val < info["min"] or val > info["max"]:
            raise ValueError(
                f"{info['label']} ({name}) must be between {info['min']} and {info['max']} "
                f"({info['unit']}). You entered: {val}."
            )
        cleaned[name] = val

    if cleaned["AveBedrms"] > cleaned["AveRooms"]:
        warnings.append(
            "Average Bedrooms is greater than Average Rooms. "
            "In typical housing data, bedrooms are a subset of total rooms."
        )

    return cleaned, warnings


def predict_house_value(model: LinearRegression, feature_values: dict) -> dict:
    """
    Predict the estimated median house value for a single validated input record.
    Returns a dictionary containing the raw dataset-unit prediction, USD value,
    feature-by-feature contributions, and helpful warnings.
    """
    cleaned, warnings = validate_feature_inputs(feature_values)
    input_df = pd.DataFrame([cleaned], columns=FEATURE_NAMES)
    raw_pred = float(model.predict(input_df)[0])
    usd_pred = raw_pred * TARGET_SCALE_USD

    if raw_pred < 0:
        warnings.append(
            "The raw linear model produced a negative estimate due to extreme input values. "
            "Real house prices cannot be negative; displayed value is clamped to $0 for readability."
        )
    elif raw_pred > 5.0:
        warnings.append(
            "The estimate exceeds $500,000. Note that the California Housing dataset "
            "caps median house values at $500,001, so values above this are extrapolations."
        )

    contributions = {
        name: float(coef * cleaned[name])
        for name, coef in zip(FEATURE_NAMES, model.coef_)
    }

    return {
        "inputs": cleaned,
        "predicted_units": raw_pred,
        "predicted_usd_raw": usd_pred,
        "predicted_usd_display": max(0.0, usd_pred),
        "intercept": float(model.intercept_),
        "contributions": contributions,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# 6b. Currency Conversion & Indian Number Formatting (Post-Prediction Only)
# ---------------------------------------------------------------------------
def validate_exchange_rate(usd_to_inr_rate) -> float:
    """
    Validate that the USD-to-INR exchange rate is a finite, strictly positive number.
    Raises ValueError on invalid input (zero, negative, NaN, Inf, or non-numeric).
    """
    try:
        rate = float(usd_to_inr_rate)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Exchange rate must be a valid number, got: {usd_to_inr_rate!r}"
        ) from exc

    if not np.isfinite(rate) or rate <= 0:
        raise ValueError(
            f"Exchange rate must be greater than zero. You entered: {usd_to_inr_rate}"
        )
    return rate


def format_usd(amount: float, show_decimals: bool = False) -> str:
    """Format a numeric amount in US Dollars (e.g., 250000 -> '$250,000')."""
    sign = "-" if amount < 0 else ""
    abs_amount = abs(float(amount))
    if show_decimals:
        return f"{sign}${abs_amount:,.2f}"
    return f"{sign}${round(abs_amount):,}"


def format_inr(amount: float) -> str:
    """
    Format a numeric amount using the Indian numbering system
    (e.g., 22500000 -> '₹2,25,00,000', 1234567 -> '₹12,34,567').
    """
    sign = "-" if amount < 0 else ""
    rounded_int = int(round(abs(float(amount))))
    digits = str(rounded_int)
    if len(digits) <= 3:
        formatted = digits
    else:
        last_three = digits[-3:]
        remaining = digits[:-3]
        groups = []
        while len(remaining) > 2:
            groups.insert(0, remaining[-2:])
            remaining = remaining[:-2]
        if remaining:
            groups.insert(0, remaining)
        formatted = ",".join(groups) + "," + last_three
    return f"{sign}₹{formatted}"


def _format_compact_number(value: float) -> str:
    """Format with up to 2 decimal places, dropping redundant trailing zeros."""
    text = f"{value:,.2f}"
    if text.endswith(".00"):
        return text[:-3]
    if text.endswith("0"):
        return text[:-1]
    return text


def format_inr_lakhs(amount: float) -> str:
    """Format an INR amount in Lakhs (1 Lakh = 1,00,000)."""
    sign = "-" if amount < 0 else ""
    lakhs = abs(float(amount)) / 100_000.0
    label = "Lakh" if round(lakhs, 2) == 1.0 else "Lakhs"
    return f"{sign}₹{_format_compact_number(lakhs)} {label}"


def format_inr_crore(amount: float) -> str:
    """Format an INR amount in Crore (1 Crore = 1,00,00,000)."""
    sign = "-" if amount < 0 else ""
    crore = abs(float(amount)) / 10_000_000.0
    return f"{sign}₹{_format_compact_number(crore)} Crore"


def convert_prediction_currency(
    predicted_units: float,
    usd_to_inr_rate: float = DEFAULT_USD_TO_INR_RATE,
    clamp_negative: bool = True,
) -> dict:
    """
    Convert a raw California Housing model prediction (in units of $100,000) into
    USD and INR strictly AFTER model inference.

    Does NOT alter the model or dataset in any way.
    """
    rate = validate_exchange_rate(usd_to_inr_rate)
    usd_raw = float(predicted_units) * TARGET_SCALE_USD
    usd_value = max(0.0, usd_raw) if clamp_negative else usd_raw
    inr_value = usd_value * rate

    return {
        "predicted_units": float(predicted_units),
        "usd_to_inr_rate": rate,
        "usd_raw": usd_raw,
        "usd_value": usd_value,
        "inr_value": inr_value,
        "usd_formatted": format_usd(usd_value, show_decimals=False),
        "usd_formatted_exact": format_usd(usd_value, show_decimals=True),
        "inr_formatted": format_inr(inr_value),
        "inr_lakhs_formatted": format_inr_lakhs(inr_value),
        "inr_crore_formatted": format_inr_crore(inr_value),
    }


def fetch_live_usd_to_inr_rate(timeout: float = 5.0) -> tuple[float, str, str]:
    """
    Optionally fetch a live USD-to-INR exchange rate from open.er-api.com.
    Returns (rate, source_name, last_updated_utc).
    Raises RuntimeError if internet access or the API is unavailable.
    """
    url = "https://open.er-api.com/v6/latest/USD"
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "CaliforniaHousingPredictor/1.0"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        inr_rate = payload.get("rates", {}).get("INR")
        if inr_rate is None:
            raise RuntimeError("API response did not contain an INR exchange rate.")
        validated_rate = validate_exchange_rate(inr_rate)
        updated = str(payload.get("time_last_update_utc", "Unknown time"))
        return validated_rate, "open.er-api.com", updated
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError, RuntimeError) as exc:
        raise RuntimeError(
            f"Could not fetch live exchange rate ({exc}). "
            "Continuing with your manually configured USD-to-INR rate."
        ) from exc


# ---------------------------------------------------------------------------
# 7. Save / Load Artifacts
# ---------------------------------------------------------------------------
def save_artifacts(
    model: LinearRegression,
    metrics: dict,
    summary: dict,
    coef_df: pd.DataFrame,
) -> None:
    """Persist trained model, evaluation metrics, summary, and coefficients."""
    ensure_directories()
    joblib.dump(model, MODEL_PATH)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    coef_df.to_csv(COEFFICIENTS_PATH, index=False)


def load_saved_model() -> tuple[LinearRegression, dict]:
    """Load the saved Linear Regression model and metrics JSON from outputs/."""
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        raise FileNotFoundError(
            "Trained model files were not found. Please run `python train_model.py` first."
        )
    model = joblib.load(MODEL_PATH)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return model, metrics


# ---------------------------------------------------------------------------
# 8. Interactive CLI Prediction Mode
# ---------------------------------------------------------------------------
def run_interactive_cli_prediction(model: LinearRegression) -> None:
    """Allow the user to enter 8 housing features in the terminal and get an estimate."""
    print("\n" + "=" * 70)
    print("INTERACTIVE HOUSE PRICE PREDICTION")
    print("=" * 70)
    print("Enter the 8 housing features (press Enter to use the suggested default).")
    print("Type 'q' at any prompt to exit.\n")

    user_inputs = {}
    for name in FEATURE_NAMES:
        info = FEATURE_INFO[name]
        while True:
            prompt = (
                f"  {info['label']} [{name}] "
                f"({info['unit']}, range {info['min']} to {info['max']}, default {info['default']}): "
            )
            raw = input(prompt).strip()
            if raw.lower() == "q":
                print("Prediction cancelled by user.")
                return
            if raw == "":
                user_inputs[name] = info["default"]
                break
            try:
                value = float(raw)
                if not np.isfinite(value) or value < info["min"] or value > info["max"]:
                    print(f"    [Error] Enter a number between {info['min']} and {info['max']}.")
                    continue
                user_inputs[name] = value
                break
            except ValueError:
                print("    [Error] Invalid number. Please enter a numeric value.")

    result = predict_house_value(model, user_inputs)
    print("\n" + "-" * 70)
    print("PREDICTION RESULT")
    print("-" * 70)
    print(f"Raw model output (units of $100,000): {result['predicted_units']:.4f}")
    print(f"Estimated Median House Value:         ${result['predicted_usd_display']:,.2f}")
    for w in result["warnings"]:
        print(f"[Note] {w}")
    print(
        "\nDisclaimer: This is an estimated value generated by a Linear Regression model "
        "trained on 1990 California census data — NOT a guaranteed real-world market price."
    )


def main() -> None:
    """
    Standalone entry point: loads saved model (or trains one if missing) and runs
    interactive CLI prediction.
    """
    try:
        model, metrics = load_saved_model()
        print("Loaded trained Linear Regression model successfully.")
        print(f"Test R² Score: {metrics['r2_score']:.4f} | RMSE: ${metrics['rmse_usd']:,.2f}")
    except FileNotFoundError:
        print("No saved model found. Running quick training first...")
        df = load_dataset()
        summary = inspect_dataset(df, verbose=True)
        X_train, X_test, y_train, y_test = preprocess_data(df)
        model = train_linear_regression(X_train, y_train)
        metrics, y_pred = evaluate_model(model, X_train, y_train, X_test, y_test)
        coef_df = get_coefficients_dataframe(model)
        save_eda_graphs(df)
        save_performance_graphs(X_test, y_test, y_pred)
        save_artifacts(model, metrics, summary, coef_df)
        print("Training completed and model saved.")

    while True:
        run_interactive_cli_prediction(model)
        again = input("\nWould you like to predict another house value? (y/n): ").strip().lower()
        if again not in ("y", "yes"):
            print("Thank you for using the California Housing Price Predictor!")
            break


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nProgram exited by user.")
        sys.exit(0)
