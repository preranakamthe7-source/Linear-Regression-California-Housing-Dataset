# Linear Regression – California Housing Dataset

A complete, beginner-friendly **Machine Learning** project that predicts **median house values in California** using **Multiple Linear Regression** (`scikit-learn`), complete with Exploratory Data Analysis (EDA), 9 saved visualizations, evaluation metrics, an interactive CLI predictor, and a modern **Streamlit** web GUI.

> **Note:** The target variable (`MedHouseVal`) is measured in units of **$100,000**. For example, a predicted value of `2.0647` means approximately **$206,473.61**. All predictions are *statistical estimates* based on historical 1990 California census data — **not** guaranteed real-world market prices.

---

## 📁 Project Folder Structure

```text
ML_Task1_Linear_Regression/
│
├── data/
│   └── california_housing.csv          # Local copy saved automatically after loading from scikit-learn
├── outputs/
│   ├── graphs/                         # 9 generated EDA & model performance PNG graphs
│   │   ├── 01_target_distribution.png
│   │   ├── 02_correlation_heatmap.png
│   │   ├── 03_medinc_vs_medhouseval.png
│   │   ├── 04_houseage_vs_medhouseval.png
│   │   ├── 05_geographic_distribution.png
│   │   ├── 06_actual_vs_predicted.png
│   │   ├── 07_residual_distribution.png
│   │   ├── 08_residuals_vs_predicted.png
│   │   └── 09_regression_prediction_viz.png
│   ├── dataset_summary.json            # Dataset inspection summary
│   ├── linear_regression_model.joblib  # Saved trained Linear Regression model
│   ├── model_coefficients.csv          # Learned feature coefficients table
│   └── model_metrics.json              # Evaluation metrics (MAE, MSE, RMSE, R²)
├── screenshots/                        # Save your own VS Code / GUI screenshots here
├── app.py                              # Interactive Streamlit web GUI
├── train_model.py                      # End-to-end training, evaluation & graphing script
├── linear_regression.py                # Core ML module + interactive CLI predictor
├── requirements.txt                    # Required Python libraries
├── README.md                           # Setup guide, explanations & viva Q&A
├── PROJECT_REPORT.md                   # Complete 24-section academic project report
└── .gitignore                          # Git ignore rules
```

---

## 🧠 How the Project Works (Beginner-Friendly)

1. **Dataset Loading (`fetch_california_housing`)**: Loads 20,640 California census block groups with 8 numerical input features and 1 target column (`MedHouseVal`).
2. **Preprocessing**: Converts the data into a Pandas DataFrame, checks shape, data types, missing values (`0`), duplicates (`0`), and statistical summaries. Splits the data into **80% training (16,512 rows)** and **20% testing (4,128 rows)** with `random_state=42`.
3. **Exploratory Data Analysis (EDA)**: Generates 5 clearly labeled graphs showing target distribution, correlations, income vs price, house age vs price, and a California geographic price map.
4. **Model Training (`LinearRegression`)**: Learns one straight-line equation:
   $$\hat{y} = b_0 + b_1 x_1 + b_2 x_2 + \dots + b_8 x_8$$
   by minimizing the sum of squared differences between actual and predicted house values (Ordinary Least Squares).
5. **Evaluation**: Tests predictions on unseen 20% test data using **MAE**, **MSE**, **RMSE**, and **R² Score**, and generates 4 performance plots.
6. **Interactive Prediction**: Validates user input for all 8 features and predicts the estimated median house value in both dataset units and USD — available in both the terminal (`linear_regression.py`) and the Streamlit GUI (`app.py`).

### Feature Descriptions & Importance

| # | Feature | Unit / Meaning | Correlation with Price | Why It Matters |
|---|---------|----------------|------------------------|----------------|
| 1 | `MedInc` | Median income in $10,000s | **+0.6881** | Strongest predictor — higher-income neighborhoods typically have higher home prices. |
| 2 | `HouseAge` | Median house age (years) | +0.1056 | Captures neighborhood maturity; older coastal areas can still be expensive. |
| 3 | `AveRooms` | Average rooms per household | +0.1519 | Larger homes usually command higher prices. |
| 4 | `AveBedrms` | Average bedrooms per household | -0.0467 | Complements `AveRooms`; helps distinguish bedroom-heavy rentals from spacious homes. |
| 5 | `Population` | Total block group population | -0.0246 | Reflects neighborhood size and density. |
| 6 | `AveOccup` | Average members per household | -0.0237 | Very high occupancy often indicates denser or lower-cost housing. |
| 7 | `Latitude` | North–South coordinate (CA) | -0.1442 | Captures regional differences between Northern and Southern California. |
| 8 | `Longitude` | East–West coordinate (CA) | -0.0460 | Together with Latitude, distinguishes expensive coastal zones from inland areas. |
| Target | `MedHouseVal` | Median house value ($100,000s) | 1.0000 | Value the model learns to predict (capped at `5.00001` in census data). |

---

## 📄 Explanation of Every Python File

- **[`linear_regression.py`](linear_regression.py)**: The reusable core module. Defines paths, feature metadata/ranges (`FEATURE_INFO`), dataset loading with local CSV fallback (`load_dataset`), inspection (`inspect_dataset`), train/test splitting (`preprocess_data`), plotting functions (`save_eda_graphs`, `save_performance_graphs`), model training/evaluation (`train_linear_regression`, `evaluate_model`), input validation (`validate_feature_inputs`), prediction breakdown (`predict_house_value`), and an interactive terminal prediction loop (`main`).
- **[`train_model.py`](train_model.py)**: The main pipeline runner. Calls the functions in `linear_regression.py` in sequence, prints every stage's real results clearly, saves all 9 graphs to `outputs/graphs/`, saves the model and metrics to `outputs/`, and runs a sample prediction check.
- **[`app.py`](app.py)**: The beginner-friendly **Streamlit** web interface with 4 tabs: **Predict House Value** (8 validated inputs, neighborhood presets, **INR / USD currency dropdown defaulting to INR**, configurable exchange rate starting at ₹90/USD, optional live exchange-rate fetch with offline fallback, Indian numbering format with Lakhs & Crore, and step-by-step equation breakdown), **Model Evaluation** (MAE, MSE, RMSE, R² in original `$100,000` target scale, learned coefficients), **Graphs & EDA** (all 9 saved charts with explanations), and **Dataset Explorer** (first rows, shape, summary statistics, feature descriptions).

### 💱 Currency Conversion Feature (Post-Prediction Only)
- **Default currency:** `INR – Indian Rupee (₹)` (switchable to `USD – United States Dollar ($)` anytime from the sidebar).
- **Model integrity:** The original Linear Regression model and California Housing dataset remain completely unchanged in units of `$100,000` USD. Currency conversion happens strictly *after* model inference:
  - `USD = Predicted Model Value × 100,000`
  - `INR = USD × USD-to-INR Exchange Rate`
- **Exchange rate:** Configurable starting at an illustrative default of **`₹90.00` per USD** (not a live rate). An optional **Fetch Live Rate** button queries `open.er-api.com` and safely falls back to the manual rate if internet access is unavailable.
- **Dynamic updates:** Switching currency or updating the exchange rate updates the displayed prediction immediately without retraining the model.
- **Indian number formatting:** Displays values such as `₹2,25,00,000`, `₹225 Lakhs`, and `₹2.25 Crore` (illustrative example for a hypothetical `2.5` model prediction at `₹90/USD`).

---

## 📊 Actual Execution Results

Verified on Python 3.12.10 with `scikit-learn` (`random_state=42`, 80/20 split):

| Metric | Value (Dataset Units) | Approx. USD Equivalent |
|--------|-----------------------|------------------------|
| **Training Set Size** | 16,512 rows × 8 features | — |
| **Test Set Size** | 4,128 rows × 8 features | — |
| **MAE** | `0.5332` | **$53,320.01** |
| **MSE** | `0.5559` | — |
| **RMSE** | `0.7456` | **$74,558.14** |
| **Test R² Score** | `0.5758` (57.58%) | — |
| **Train R² Score** | `0.6126` (61.26%) | — |
| **Intercept (`b0`)** | `-37.023278` | — |

### Sample Validated Predictions

| Scenario | Predicted Units ($100k) | Estimated Median Value (USD) |
|----------|-------------------------|------------------------------|
| Average California Block Group | `2.0647` | **$206,473.61** |
| Coastal High-Income (Bay Area style) | `4.2535` | **$425,354.73** |
| Southern CA Suburban (LA/OC style) | `2.7521` | **$275,205.10** |
| Inland Affordable (Central Valley style) | `1.1174` | **$111,742.82** |

---

## 💻 Step-by-Step Execution Instructions (Windows PowerShell + VS Code)

### 1. Create or Locate the Project Folder
If you are creating it from scratch in your desired location:
```powershell
mkdir ML_Task1_Linear_Regression
cd ML_Task1_Linear_Regression
```
*(In this workspace, the project is already located at `C:\Users\Prerane kamthe\.gemini\antigravity\scratch\ML_Task1_Linear_Regression`.)*

### 2. Open the Folder in VS Code
```powershell
code .
```
Or open **VS Code → File → Open Folder…** and select `ML_Task1_Linear_Regression`.

### 3. Create a Virtual Environment
Open the integrated terminal in VS Code (**Ctrl + `**) using PowerShell, then run:
```powershell
python -m venv venv
```

### 4. Activate the Virtual Environment in PowerShell
```powershell
.\venv\Scripts\Activate.ps1
```
You should see `(venv)` at the beginning of your PowerShell prompt.

> If PowerShell blocks script execution, run this once and retry activation:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```

### 5. Install Required Libraries
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 6. Run the Training Script
```powershell
python train_model.py
```
This loads the California Housing dataset, prints preprocessing details, trains Linear Regression, prints MAE/MSE/RMSE/R², generates all 9 graphs in `outputs/graphs/`, and saves the trained model in `outputs/`.

To test the **interactive terminal predictor**:
```powershell
python linear_regression.py
```

### 7. Run the Streamlit GUI Application
```powershell
streamlit run app.py
```
Your default browser will open automatically (usually at `http://localhost:8501`). Press `Ctrl + C` in the terminal to stop the server.

### 8. View Generated Graphs
In VS Code Explorer, expand `outputs/graphs/` and click any `.png` file to preview it. You can also view all 9 graphs with explanations inside the **Graphs & EDA** tab of the Streamlit GUI.

### 9. Take Project Screenshots (For Submission)
Use Windows Snipping Tool (**Win + Shift + S**) and save genuine screenshots into the `screenshots/` folder:
- `01_terminal_training_output.png` — terminal showing metrics and completed pipeline
- `02_gui_prediction_tab.png` — Streamlit GUI displaying a predicted house value
- `03_gui_metrics_tab.png` — Streamlit GUI showing MAE, MSE, RMSE, R², and coefficients
- `04_gui_graphs_tab.png` — Streamlit GUI showing generated visualizations

### 10. Troubleshooting Common Errors

| Issue | Solution |
|-------|----------|
| `python` not recognized | Reinstall Python 3.10+ from python.org and check **"Add Python to PATH"**, or try `py -m venv venv`. |
| `Activate.ps1 cannot be loaded because running scripts is disabled` | Run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`, then re-run `.\venv\Scripts\Activate.ps1`. |
| `ModuleNotFoundError: No module named 'sklearn'` | Make sure `(venv)` is active and run `pip install -r requirements.txt`. |
| `fetch_california_housing` download error | Check your internet connection for the first download. Once fetched, scikit-learn caches it and our script also saves `data/california_housing.csv`. |
| `streamlit` command not found | Ensure `(venv)` is active and run `python -m streamlit run app.py`. |
| Port 8501 already in use | Run `streamlit run app.py --server.port 8502`. |
| `Trained model files were not found` in GUI | Run `python train_model.py` first before launching `streamlit run app.py`. |

---

## 🎤 18 Viva Questions & Answers

1. **What type of Machine Learning problem is this?**
   It is a **Supervised Regression** problem because the dataset contains labeled target values (`MedHouseVal`) that are continuous numbers (house prices), not categories.

2. **What is Linear Regression?**
   Linear Regression is a supervised learning algorithm that models the relationship between input features ($X$) and a continuous target variable ($y$) by fitting the best straight line (or hyperplane in multiple dimensions).

3. **Why is this called *Multiple* Linear Regression instead of *Simple* Linear Regression?**
   Simple Linear Regression uses 1 input feature, whereas Multiple Linear Regression uses multiple input features — here, all **8** housing features.

4. **What is the equation of Multiple Linear Regression?**
   $\hat{y} = b_0 + b_1 x_1 + b_2 x_2 + \dots + b_n x_n$, where $b_0$ is the intercept and $b_1 \dots b_n$ are the learned feature coefficients.

5. **How does `LinearRegression().fit(X_train, y_train)` learn the best coefficients?**
   It uses **Ordinary Least Squares (OLS)**, which mathematically finds the intercept and coefficients that minimize the sum of squared residuals $\sum (y_i - \hat{y}_i)^2$.

6. **What is the target variable scale in the California Housing dataset?**
   `MedHouseVal` is measured in units of **$100,000**. So a value of `3.2` equals `$320,000`.

7. **Why do we split the dataset into 80% training and 20% testing?**
   The model learns from the 80% training data and is evaluated on the unseen 20% test data to check how well it generalizes to new records rather than simply memorizing training rows.

8. **What does `random_state=42` do?**
   It fixes the random seed used during shuffling/splitting so that anyone running the code gets the exact same train/test split and reproducible metrics.

9. **Which feature has the strongest linear correlation with median house value?**
   **`MedInc` (Median Income)** has the strongest positive Pearson correlation (**+0.6881**) with `MedHouseVal`.

10. **What is the difference between MAE, MSE, and RMSE?**
    - **MAE** averages the absolute errors $|y - \hat{y}|$ (easy to interpret in the same unit as the target).
    - **MSE** averages the squared errors $(y - \hat{y})^2$ (penalizes large errors heavily, but in squared units).
    - **RMSE** is the square root of MSE (penalizes large errors heavily while staying in the same unit as the target).

11. **What does our R² score of 0.5758 mean?**
    It means our Linear Regression model explains **57.58%** of the variance in unseen California median house values. The remaining ~42.4% is due to non-linear relationships, capped prices, and missing real-world factors (e.g., school ratings, exact square footage, proximity to the ocean).

12. **Is our model overfitting or underfitting?**
    Since Train R² (`0.6126`) and Test R² (`0.5758`) are very close, there is **no overfitting**. However, the model is **slightly underfitting** because a straight-line model cannot capture complex non-linear patterns like California's coastline pricing.

13. **What is a residual?**
    A residual is the prediction error for a single record: $\text{Residual} = \text{Actual} - \text{Predicted}$. Ideally, residuals are centered around `0` with no strong pattern.

14. **Why is there a vertical spike at 5.0 in the target distribution and actual-vs-predicted plots?**
    In the original 1990 U.S. Census data, median house values above **$500,000** were capped at `5.00001`. There are **992** such capped records in the dataset.

15. **Why does `AveBedrms` have a large positive coefficient (`+0.7831`) even though its direct correlation with `MedHouseVal` is slightly negative (`-0.0467`)?**
    This happens due to **multicollinearity** — `AveBedrms` and `AveRooms` are strongly correlated (`+0.85`). When both are included together, Linear Regression balances a negative `AveRooms` weight (`-0.1233`) with a positive `AveBedrms` weight (`+0.7831`), effectively capturing the bedroom-to-room ratio.

16. **Why can Linear Regression sometimes output a negative price or an unrealistically high price?**
    Because a linear equation has no upper or lower bounds. For extreme or out-of-range inputs (like outliers in `AveBedrms`), the plane can extrapolate below `0` or far above `5.0`. That is why input validation and range warnings are essential.

17. **What are two advantages of using Linear Regression?**
    It is fast to train, requires minimal computation, and is highly **interpretable** because each coefficient directly shows how a feature changes the prediction.

18. **How could you improve the model's accuracy in future work?**
    You could try **feature engineering** (e.g., rooms per person, bedroom ratio, distance to coast/cities), **outlier handling**, **Ridge/Lasso regularization**, or non-linear models like **Random Forest**, **Gradient Boosting**, or **XGBoost**.

---

## 📚 References

- Scikit-learn Documentation – `fetch_california_housing`: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html
- Scikit-learn Documentation – `LinearRegression`: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html
- Pace, R. K., & Barry, R. (1997). *Sparse spatial autoregressions.* Statistics & Probability Letters, 33(3), 291–297.
- Streamlit Documentation: https://docs.streamlit.io/
