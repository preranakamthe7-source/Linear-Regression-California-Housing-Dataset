# PROJECT REPORT

---

## 1. Cover Page

<div align="center">

### **MACHINE LEARNING PRACTICAL – TASK 1**

# **Linear Regression – California Housing Dataset**

**A Project Report Submitted in Partial Fulfillment of the Requirements for the Degree of**  
**Bachelor of Engineering (Third Year – Computer Engineering)**

| Field | Details |
|-------|---------|
| **Course / Subject** | Machine Learning Laboratory |
| **Task Number** | Project Task 1 |
| **Algorithm Used** | Multiple Linear Regression (Ordinary Least Squares) |
| **Dataset** | California Housing Dataset (`sklearn.datasets.fetch_california_housing`) |
| **Submitted By** | `[Your Name]` |
| **Roll Number** | `[Your Roll No.]` |
| **Division / Semester** | `[Your Division / Semester]` |
| **Guided By** | `[Guide / Faculty Name]` |
| **Department** | Department of Computer Engineering |
| **College / Institute** | `[Your College Name]` |
| **Academic Year** | 2026–2027 |

</div>

---

## 2. Project Title

**House Price Prediction Using Multiple Linear Regression on the California Housing Dataset**

---

## 3. Abstract

Predicting residential property prices accurately is an important real-world problem in real estate, banking, urban planning, and financial risk analysis. Traditional manual valuation relies on subjective judgment and time-consuming market surveys. This project implements a supervised Machine Learning system using **Multiple Linear Regression** to estimate median house values in California from eight numerical demographic, structural, and geographic features provided by the **California Housing Dataset** (20,640 block groups).

The complete pipeline includes dataset loading via `scikit-learn`, data inspection and preprocessing (missing-value verification, duplicate detection, statistical profiling, and an 80/20 train–test split with `random_state=42`), Exploratory Data Analysis (EDA) with five visualizations, Ordinary Least Squares model training, evaluation using MAE, MSE, RMSE, and R² Score, and four diagnostic performance plots. On the unseen test set of 4,128 records, the model achieved **MAE = 0.5332 (~$53,320.01)**, **MSE = 0.5559**, **RMSE = 0.7456 (~$74,558.14)**, and **R² = 0.5758**, closely matching the training R² of **0.6126**, indicating no overfitting. A validated command-line predictor and an interactive **Streamlit** web application were developed to allow end users to input housing features and receive estimated house values in US dollars along with a transparent equation breakdown.

---

## 4. Introduction

Machine Learning (ML) enables computer systems to learn patterns directly from historical data and make predictions on unseen records without explicitly programming fixed rules. In **supervised regression**, an algorithm learns a mapping from numerical input variables (features) to a continuous numerical output (target).

**Linear Regression** is one of the most foundational, interpretable, and widely studied regression algorithms. It models the target variable as a weighted sum of input features plus a constant intercept term. Because of its simplicity, speed, and transparent mathematics, it serves as an ideal baseline model for beginners studying Machine Learning.

In this project, Multiple Linear Regression is applied to the **California Housing Dataset**, derived from the 1990 U.S. Census. Each row summarizes a California census block group (typically 600–3,000 people) using features such as median income, median house age, average rooms, average bedrooms, population, average occupancy, latitude, and longitude. The goal is to predict the block group's median house value (`MedHouseVal`, measured in units of $100,000).

---

## 5. Problem Statement

Given eight numerical attributes describing a residential block group in California (`MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude`, and `Longitude`), design, implement, evaluate, and deploy a **Linear Regression** model capable of predicting the continuous **median house value (`MedHouseVal`)** for unseen neighborhoods while providing visual diagnostics, evaluation metrics, input validation, and an easy-to-use graphical interface.

---

## 6. Objectives

1. To load and explore the California Housing Dataset using `scikit-learn` and Pandas.
2. To perform data preprocessing including shape inspection, missing-value checks, duplicate checks, statistical summaries, and an 80/20 reproducible train–test split (`random_state=42`).
3. To conduct Exploratory Data Analysis (EDA) through five clearly labeled visualizations explaining key patterns in the data.
4. To train a Multiple Linear Regression model using `sklearn.linear_model.LinearRegression` and inspect its learned coefficients and intercept.
5. To evaluate model accuracy using MAE, MSE, RMSE, and R² Score on unseen test data.
6. To generate and save four model performance plots inside `outputs/graphs/`.
7. To build a validated house price prediction feature that converts predictions into US dollars and clearly states they are estimates.
8. To develop a clean, responsive **Streamlit** GUI displaying predictions, evaluation metrics, graphs, and dataset details.
9. To document the project thoroughly for academic practical submission and viva defense.

---

## 7. Existing System

Conventional approaches to estimating property values rely primarily on:
- **Manual Appraisal by Brokers / Valuers:** Experts inspect comparable nearby sales and assign values based on personal experience. This approach is slow, costly, and susceptible to subjective bias.
- **Simple Rule-of-Thumb Formulas:** Static formulas (e.g., multiplying average income or square footage by a fixed regional constant) ignore the combined effect of multiple interacting features such as location, room count, and household density.

**Limitations of the Existing System:**
- Time-consuming when evaluating thousands of neighborhoods.
- Lacks repeatability and statistical error measurement.
- Does not quantify how strongly each factor contributes to the estimated price.

---

## 8. Proposed System

The proposed system automates median house value estimation using a structured, reproducible **Python + Scikit-learn** Machine Learning pipeline paired with an interactive **Streamlit** graphical interface.

**Key Features of the Proposed System:**
- Automated loading and local caching (`data/california_housing.csv`) of the California Housing Dataset.
- Thorough preprocessing verification before model fitting.
- Nine automatically generated, high-resolution EDA and model diagnostic charts stored in `outputs/graphs/`.
- Saved reusable model artifact (`outputs/linear_regression_model.joblib`) and metrics JSON (`outputs/model_metrics.json`).
- Strict input validation (numeric checks, finiteness checks, realistic California coordinate/feature ranges, and bedroom-vs-room sanity warnings).
- Both **CLI** (`linear_regression.py`) and **Web GUI** (`app.py`) prediction interfaces showing estimated values in USD with a transparent formula breakdown and clear disclaimer.

---

## 9. Dataset Description

The **California Housing Dataset** is a standard benchmark dataset built into `scikit-learn` (`fetch_california_housing(as_frame=True)`), originally introduced by Pace and Barry (1997) using 1990 U.S. Census data.

- **Total Records (Rows):** 20,640 census block groups
- **Total Columns:** 9 (8 input features + 1 target variable)
- **Data Types:** All 9 columns are `float64`
- **Missing Values:** 0
- **Duplicate Rows:** 0
- **Target Capping:** 992 records are capped at the maximum value `5.0` ($500,000+)

### Feature Details

| # | Feature Name | Description | Min | Mean | Median (50%) | Max | Correlation with Target |
|---|--------------|-------------|-----|------|--------------|-----|-------------------------|
| 1 | `MedInc` | Median income in block group (units of $10,000) | 0.4999 | 3.8707 | 3.5348 | 15.0001 | **+0.6881** |
| 2 | `HouseAge` | Median house age in block group (years) | 1.0000 | 28.6395 | 29.0000 | 52.0000 | +0.1056 |
| 3 | `AveRooms` | Average total rooms per household | 0.8462 | 5.4290 | 5.2291 | 141.9091 | +0.1519 |
| 4 | `AveBedrms` | Average bedrooms per household | 0.3333 | 1.0967 | 1.0488 | 34.0667 | -0.0467 |
| 5 | `Population` | Total block group population | 3.0000 | 1425.4767 | 1166.0000 | 35682.0000 | -0.0246 |
| 6 | `AveOccup` | Average household members | 0.6923 | 3.0707 | 2.8181 | 1243.3333 | -0.0237 |
| 7 | `Latitude` | Geographic latitude (degrees North) | 32.5400 | 35.6319 | 34.2600 | 41.9500 | -0.1442 |
| 8 | `Longitude` | Geographic longitude (degrees West) | -124.3500 | -119.5697 | -118.4900 | -114.3100 | -0.0460 |
| **Target** | `MedHouseVal` | Median house value (units of **$100,000**) | 0.1500 | 2.0686 | 1.7970 | 5.0000 | 1.0000 |

---

## 10. Software and Hardware Requirements

### Software Requirements
- **Operating System:** Windows 10 / 11 (64-bit)
- **Programming Language:** Python 3.12.10 (compatible with Python 3.10+)
- **Code Editor / IDE:** Visual Studio Code (VS Code)
- **Core Libraries (`requirements.txt`):**
  - `numpy>=1.26.0` (numerical computing)
  - `pandas>=2.1.0` (DataFrame manipulation and analysis)
  - `scikit-learn>=1.4.0` (dataset, train/test split, Linear Regression, metrics)
  - `matplotlib>=3.8.0` (plotting and saving graphs)
  - `seaborn>=0.13.0` (statistical data visualizations)
  - `joblib>=1.3.0` (saving/loading the trained model)
  - `streamlit>=1.32.0` (interactive web GUI)
- **Browser:** Any modern web browser (Chrome, Edge, Firefox) for viewing the Streamlit app.

### Hardware Requirements
- **Processor:** Intel Core i3 / AMD Ryzen 3 or higher (dual-core minimum)
- **RAM:** 4 GB minimum (8 GB recommended)
- **Storage:** ~500 MB free disk space (for virtual environment, packages, dataset, and saved graphs)
- **Internet Connection:** Required once for package installation and initial dataset download.

---

## 11. System Architecture

The system follows a modular, sequential pipeline separating core ML logic (`linear_regression.py`), training orchestration (`train_model.py`), and user presentation (`app.py`):

```mermaid
flowchart TD
    A["California Housing Dataset<br/>(fetch_california_housing)"] --> B["Data Loading & Local Cache<br/>(data/california_housing.csv)"]
    B --> C["Data Inspection & Preprocessing<br/>(Shape, Nulls, Duplicates, Summary)"]
    C --> D["EDA Visualizations<br/>(5 PNG Graphs in outputs/graphs/)"]
    C --> E["Train / Test Split<br/>(80% Train / 20% Test, random_state=42)"]
    E --> F["Linear Regression Training<br/>(model.fit on X_train, y_train)"]
    F --> G["Prediction & Evaluation<br/>(MAE, MSE, RMSE, R² on Test Set)"]
    G --> H["Performance Visualizations<br/>(4 PNG Graphs in outputs/graphs/)"]
    F --> I["Saved Model & Artifacts<br/>(joblib, JSON, CSV in outputs/)"]
    G --> I
    I --> J["Interactive CLI Predictor<br/>(linear_regression.py)"]
    I --> K["Streamlit Web GUI<br/>(app.py)"]
```

---

## 12. Algorithm Explanation

**Multiple Linear Regression** assumes that the continuous target value $y$ can be approximated by a linear combination of the $n$ input features $x_1, x_2, \dots, x_n$:

$$\hat{y} = b_0 + b_1 x_1 + b_2 x_2 + \dots + b_n x_n$$

Where:
- $\hat{y}$ is the predicted median house value (in $100,000s),
- $b_0$ is the **intercept** (baseline value when all features are 0),
- $b_1, b_2, \dots, b_n$ are the **coefficients (weights)** representing how much $\hat{y}$ changes when a single feature increases by 1 unit while all other features remain constant.

### How the Model Learns: Ordinary Least Squares (OLS)
During `model.fit(X_train, y_train)`, scikit-learn computes the optimal vector of parameters $b$ that minimizes the **Residual Sum of Squares (RSS)**:

$$\text{RSS} = \sum_{i=1}^{m} (y_i - \hat{y}_i)^2$$

In matrix form, the closed-form normal equation solution is:

$$\hat{\beta} = (X^T X)^{-1} X^T y$$

*(In practice, scikit-learn solves this efficiently using Singular Value Decomposition via `scipy.linalg.lstsq` for numerical stability.)*

---

## 13. Data Preprocessing

The following preprocessing operations were executed in `train_model.py` / `linear_regression.py`:

1. **Dataset Import:** Loaded using `fetch_california_housing(as_frame=True)` and combined into a single Pandas DataFrame using `pd.concat([california.data, california.target.rename("MedHouseVal")], axis=1)`.
2. **Shape Check:** Confirmed **20,640 rows × 9 columns**.
3. **Preview (`head()`):** Verified realistic numerical records across all columns.
4. **Info Check (`df.info()`):** Confirmed all 9 columns are `float64` using ~1.4 MB of memory.
5. **Missing Value Check (`df.isnull().sum()`):** Confirmed **0 missing values** across every column.
6. **Duplicate Check (`df.duplicated().sum()`):** Confirmed **0 duplicate rows**.
7. **Statistical Summary (`df.describe()`):** Identified wide feature scales (e.g., `Population` up to 35,682 vs `AveBedrms` median 1.05) and notable extreme outliers in `AveRooms` (max 141.91), `AveBedrms` (max 34.07), and `AveOccup` (max 1,243.33).
8. **Feature–Target Separation:** Separated the 8 independent variables (`X`) from the dependent variable (`y = MedHouseVal`).
9. **Train–Test Split:** Split into **80% training (16,512 rows)** and **20% testing (4,128 rows)** using `train_test_split(..., test_size=0.20, random_state=42)`.

---

## 14. Exploratory Data Analysis

Five EDA graphs were generated and saved to `outputs/graphs/`:

1. **`01_target_distribution.png` — Distribution of Median House Values:**  
   Most block groups fall between `$100,000` and `$300,000`, with a **mean of 2.0686 ($206,856)** and a **median of 1.7970 ($179,700)**. The right-skewed distribution has a sharp artificial spike at `5.0` ($500,000) caused by census value capping (992 records).

2. **`02_correlation_heatmap.png` — Feature Correlation Heatmap:**  
   `MedInc` exhibits the strongest positive linear correlation with `MedHouseVal` (**+0.69**). `AveRooms` (+0.15) and `HouseAge` (+0.11) show weak positive correlations, while `Latitude` (-0.14) is weakly negative. Notably, `AveRooms` and `AveBedrms` are strongly correlated (**+0.85**), and `Latitude` and `Longitude` are strongly negatively correlated (**-0.92**, reflecting California's northwest–southeast coastline shape).

3. **`03_medinc_vs_medhouseval.png` — Median Income vs Median House Value:**  
   A clear upward linear trend (`y = 0.42x + 0.45`) confirms that higher-income block groups consistently have higher median house values. Horizontal bands at `5.0` again reflect the census price cap.

4. **`04_houseage_vs_medhouseval.png` — House Age vs Median House Value:**  
   The orange median line stays relatively flat across most ages (around 1.5–2.1), rising slightly at age 52 (another census cap for houses 52 years and older). Age alone is a weak predictor because older homes in established coastal cities remain highly valuable.

5. **`05_geographic_distribution.png` — Geographic Distribution of Housing Values:**  
   Plotting `Longitude` vs `Latitude` reconstructs the map of California. Dark red/orange high-value clusters sit directly along the coast — especially the **San Francisco Bay Area**, **Los Angeles**, and **San Diego** — while inland Central Valley regions appear predominantly blue (more affordable).

---

## 15. Linear Regression Implementation

The project organizes the implementation across three clean Python files:

- **`linear_regression.py`** — Defines reusable functions for loading data, preprocessing, EDA plotting, training (`LinearRegression().fit()`), evaluating, performance plotting, input validation, prediction breakdown, and interactive CLI input.
- **`train_model.py`** — Executes the full pipeline end-to-end, prints all outputs clearly, saves all 9 graphs to `outputs/graphs/`, persists the model/metrics/coefficients in `outputs/`, and verifies sample predictions.
- **`app.py`** — Provides a modern, responsive 4-tab Streamlit GUI for real-time predictions, evaluation metrics, graphs, and dataset exploration.

### Learned Model Parameters

**Intercept (`b0`):** `-37.023278`

| Feature | Learned Coefficient | Impact per +1 Unit (USD) |
|---------|---------------------|--------------------------|
| `AveBedrms` | `+0.783145` | `+$78,314.49` |
| `MedInc` | `+0.448675` | `+$44,867.49` |
| `Longitude` | `-0.433708` | `-$43,370.81` |
| `Latitude` | `-0.419792` | `-$41,979.25` |
| `AveRooms` | `-0.123323` | `-$12,332.33` |
| `HouseAge` | `+0.009724` | `+$972.43` |
| `AveOccup` | `-0.003526` | `-$352.63` |
| `Population` | `-0.000002` | `-$0.20` |

> **Note on Multicollinearity:** `AveBedrms` has a large positive coefficient (`+0.7831`) even though its standalone correlation with price is `-0.0467`, because `AveBedrms` and `AveRooms` are strongly correlated (`+0.85`). Together, a negative `AveRooms` coefficient and positive `AveBedrms` coefficient help the linear model adjust for the ratio of bedrooms to total rooms.

---

## 16. Model Training and Testing

- **Training Set (80%):** 16,512 records × 8 features
- **Testing Set (20%):** 4,128 records × 8 features
- **Random Seed:** `random_state=42`
- **Model Fitting:** `model.fit(X_train, y_train)`
- **Prediction Generation:** `y_pred = model.predict(X_test)`

### Sample Test & Scenario Predictions

| Case | Predicted (`$100k` units) | Estimated Value (USD) | Actual Value (if test record) |
|------|---------------------------|-----------------------|-------------------------------|
| Test Record #0 | `0.7191` | `$71,912.28` | `0.4770` (`$47,700.00`) |
| Average CA Block Group | `2.0647` | `$206,473.61` | — (hypothetical input) |
| Coastal High-Income (Bay Area style) | `4.2535` | `$425,354.73` | — (hypothetical input) |
| Southern CA Suburban (LA/OC style) | `2.7521` | `$275,205.10` | — (hypothetical input) |
| Inland Affordable (Central Valley style) | `1.1174` | `$111,742.82` | — (hypothetical input) |

---

## 17. Evaluation Metrics

The trained model was evaluated on the unseen 20% test set using four standard regression metrics:

| Metric | Formula | Value (Test Set) | Approx. USD Equivalent | Meaning |
|--------|---------|------------------|------------------------|---------|
| **MAE** | $\frac{1}{m}\sum \|y_i - \hat{y}_i\|$ | **`0.5332`** | **`$53,320.01`** | Average absolute prediction error. Easy to interpret directly in dollars. |
| **MSE** | $\frac{1}{m}\sum (y_i - \hat{y}_i)^2$ | **`0.5559`** | Squared units | Average squared error; penalizes large misses more strongly. |
| **RMSE** | $\sqrt{\text{MSE}}$ | **`0.7456`** | **`$74,558.14`** | Standard deviation-like error metric in target units; larger than MAE due to outliers and capped prices. |
| **R² Score** | $1 - \frac{\sum(y_i - \hat{y}_i)^2}{\sum(y_i - \bar{y})^2}$ | **`0.5758`** | **57.58%** variance explained | Fraction of variation in house prices explained by the model. |

**Training vs. Testing Comparison:**
- Training R² = **`0.6126`** (61.26%)
- Testing R² = **`0.5758`** (57.58%)
- Difference = **`0.0368`** (very small gap, confirming the model generalizes consistently and does **not** overfit).

Overall, for a **first baseline Linear Regression model** using only 8 census summary features, an R² of **0.5758** and MAE of **~$53,320** represent reasonable introductory performance.

---

## 18. Graphs and Results

All nine graphs were genuinely generated by executing `train_model.py` and are stored inside `outputs/graphs/`:

### Exploratory Data Analysis Graphs
1. **Distribution of Median House Values:** `outputs/graphs/01_target_distribution.png` — Shows right-skewed prices with a mean of `$206,856`, median of `$179,700`, and a cap spike at `$500,000`.
2. **Correlation Heatmap:** `outputs/graphs/02_correlation_heatmap.png` — Highlights `MedInc` (+0.69) as the dominant predictor and reveals multicollinearity between `AveRooms`/`AveBedrms` (+0.85) and `Latitude`/`Longitude` (-0.92).
3. **Median Income vs Median House Value:** `outputs/graphs/03_medinc_vs_medhouseval.png` — Confirms strong positive linear relationship (`y = 0.42x + 0.45`).
4. **House Age vs Median House Value:** `outputs/graphs/04_houseage_vs_medhouseval.png` — Demonstrates weak linear dependence on age alone.
5. **Geographic Distribution:** `outputs/graphs/05_geographic_distribution.png` — Clearly reveals expensive coastal clusters vs affordable inland regions.

### Model Performance Graphs
6. **Actual vs Predicted Values:** `outputs/graphs/06_actual_vs_predicted.png` — Points cluster reasonably around the red dashed ideal line (`R² = 0.5758`), with a vertical band at `Actual = 5.0` due to census capping and one extreme predicted outlier near `11.5`.
7. **Residual Distribution Plot:** `outputs/graphs/07_residual_distribution.png` — Bell-shaped error distribution centered very close to zero (**mean residual = `0.0035`**, **std dev = `0.7456` / `$74,557`**), with a slight right tail from under-predicted luxury homes and one far-left outlier from the extreme `AveBedrms` record.
8. **Residuals vs Predicted Values:** `outputs/graphs/08_residuals_vs_predicted.png` — Shows most errors clustered around `0`, plus a clear diagonal upper boundary caused by the `5.0` ($500,000) ceiling in the true target values.
9. **Regression Prediction Visualization:** `outputs/graphs/09_regression_prediction_viz.png` — Left panel compares the first 25 test records side-by-side (actual vs predicted). Right panel overlays predictions against `MedInc`, demonstrating the linear trend captured by the model.

---

## 19. Advantages

1. **Simple & Interpretable:** Learned coefficients clearly show how each feature moves the estimated house price up or down.
2. **Fast & Lightweight:** Trains in fractions of a second on standard student laptops without requiring a GPU.
3. **Strong Baseline:** Establishes a reproducible benchmark (`R² = 0.5758`, `RMSE = 0.7456`) against which advanced models can be compared.
4. **Complete End-to-End Usability:** Includes automated graphing, input validation, error handling, CLI mode, and a polished Streamlit web interface.
5. **Reproducible Results:** Fixed `random_state=42` guarantees identical splits and metrics across executions.

---

## 20. Limitations

1. **Linear Assumption:** A straight-line equation cannot fully capture complex non-linear patterns (such as sharp coastal price jumps within just a few kilometers).
2. **Historical 1990 Data:** The dataset reflects 1990 California census prices and does **not** represent current 2026 real estate market values.
3. **Target Value Capping:** 992 records with values above `$500,000` are capped at `5.0`, which distorts predictions and residual plots for luxury neighborhoods.
4. **Sensitivity to Outliers:** Extreme values (such as a block group with unusually high `AveBedrms` or `AveOccup`) caused one test prediction to extrapolate past `11.5` ($1.15M) and a few predictions to fall slightly below `0`.
5. **Missing Real-World Factors:** Important pricing drivers like exact square footage, school quality, crime rate, renovation status, and proximity to transit/coastline are not present in the dataset.

---

## 21. Real-Life Applications

1. **Real Estate Price Estimation:** Automated Valuation Models (AVMs) for property portals to display baseline estimates.
2. **Banking & Mortgage Assessment:** Preliminary collateral value screening before formal property appraisal.
3. **Urban Planning & Policy Analysis:** Identifying regions with housing affordability gaps or income-to-price imbalances.
4. **Investment Screening:** Rapidly comparing relative neighborhood valuations across cities and counties.
5. **Academic & Baseline Modeling:** Teaching regression fundamentals and establishing benchmark scores in data science workflows.

---

## 22. Future Scope

1. **Feature Engineering:** Create meaningful derived features such as `RoomsPerPerson`, `BedroomsPerRoom`, and `DistanceToCoast` / major city hubs (SF, LA, San Diego).
2. **Outlier Treatment & Feature Scaling:** Apply clipping/IQR filtering and `StandardScaler` so coefficients can be compared on an equal scale.
3. **Regularized Linear Models:** Compare Ordinary Least Squares with **Ridge**, **Lasso**, and **ElasticNet** regression to reduce sensitivity to multicollinearity (`AveRooms` vs `AveBedrms`).
4. **Non-Linear Algorithms:** Train and compare **Decision Tree**, **Random Forest**, **Gradient Boosting**, and **XGBoost** regressors to raise R² substantially above `0.58`.
5. **Interactive Map & Cloud Deployment:** Add an interactive map widget (e.g., Folium/PyDeck) to pick California coordinates directly and deploy the Streamlit app online for live demonstration.

---

## 23. Conclusion

This project successfully demonstrated a complete, working **Multiple Linear Regression** pipeline on the **California Housing Dataset**. After loading and verifying 20,640 clean records (zero missing values, zero duplicates), splitting 80/20 with `random_state=42`, generating five informative EDA visualizations, and training the model using `scikit-learn`, the system achieved:

- **MAE:** `0.5332` (~**$53,320.01**)
- **MSE:** `0.5559`
- **RMSE:** `0.7456` (~**$74,558.14**)
- **Test R² Score:** **`0.5758`** (57.58% variance explained; Train R² = `0.6126`)

The project met all practical objectives by producing four performance diagnostic plots, a validated prediction engine in both terminal and Streamlit GUI forms, transparent coefficient breakdowns, and clear documentation suitable for Third-Year Computer Engineering practical submission and viva evaluation.

---

## 24. References

1. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python.* Journal of Machine Learning Research, 12, 2825–2830.
2. Pace, R. K., & Barry, R. (1997). *Sparse spatial autoregressions.* Statistics & Probability Letters, 33(3), 291–297.
3. Scikit-learn Documentation — California Housing Dataset: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html
4. Scikit-learn Documentation — `LinearRegression`: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html
5. Pandas Documentation: https://pandas.pydata.org/docs/
6. Matplotlib & Seaborn Documentation: https://matplotlib.org/ and https://seaborn.pydata.org/
7. Streamlit Documentation: https://docs.streamlit.io/
