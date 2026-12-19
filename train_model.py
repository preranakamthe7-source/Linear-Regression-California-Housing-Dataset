"""
Train Model Script - California Housing Linear Regression
=========================================================
Runs the complete end-to-end Machine Learning workflow:
1. Load California Housing dataset (fetch_california_housing)
2. Inspect and preprocess data (80/20 split, random_state=42)
3. Generate & save 5 Exploratory Data Analysis (EDA) graphs
4. Train the Linear Regression model
5. Evaluate with MAE, MSE, RMSE, and R^2 Score
6. Generate & save 4 model performance graphs
7. Save model, metrics, coefficients, and dataset summary
8. Run a sample prediction check to verify everything works

Usage:
    python train_model.py
"""

from linear_regression import (
    FEATURE_INFO,
    FEATURE_NAMES,
    GRAPHS_DIR,
    MODEL_PATH,
    METRICS_PATH,
    COEFFICIENTS_PATH,
    DATASET_CSV_PATH,
    RANDOM_STATE,
    TARGET_SCALE_USD,
    TEST_SIZE,
    load_dataset,
    inspect_dataset,
    preprocess_data,
    save_eda_graphs,
    train_linear_regression,
    evaluate_model,
    get_coefficients_dataframe,
    save_performance_graphs,
    save_artifacts,
    predict_house_value,
)


def main() -> None:
    print("=" * 70)
    print("CALIFORNIA HOUSING PRICE PREDICTION - LINEAR REGRESSION PIPELINE")
    print("=" * 70)

    # Stage 1: Load dataset
    print("\n[Stage 1/6] Loading California Housing dataset from scikit-learn...")
    df = load_dataset(save_csv=True)
    print(f"Dataset loaded successfully! Local copy saved to: {DATASET_CSV_PATH}")

    # Stage 2: Data Inspection & Preprocessing
    summary = inspect_dataset(df, verbose=True)

    print("\n" + "=" * 70)
    print("STEP 2: TRAIN / TEST SPLIT")
    print("=" * 70)
    X_train, X_test, y_train, y_test = preprocess_data(
        df, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"Independent variables (X): {FEATURE_NAMES}")
    print(f"Target variable (y):       MedHouseVal (units of $100,000)")
    print(f"Training set size (80%):   {X_train.shape[0]} rows, {X_train.shape[1]} features")
    print(f"Testing set size (20%):    {X_test.shape[0]} rows, {X_test.shape[1]} features")
    print(f"Random state used:         {RANDOM_STATE}")

    # Stage 3: Exploratory Data Analysis Visualizations
    print("\n[Stage 3/6] Generating Exploratory Data Analysis (EDA) graphs...")
    eda_paths = save_eda_graphs(df, GRAPHS_DIR)
    for p in eda_paths:
        print(f"  Saved: {p.name}")

    # Stage 4: Model Training
    print("\n" + "=" * 70)
    print("STEP 3: MODEL TRAINING (LINEAR REGRESSION)")
    print("=" * 70)
    model = train_linear_regression(X_train, y_train)
    coef_df = get_coefficients_dataframe(model)
    print("Model initialized and fitted using model.fit(X_train, y_train).")
    print(f"\nModel Intercept (b0): {model.intercept_:.6f}")
    print("\nModel Coefficients (sorted by absolute magnitude):")
    print(coef_df.to_string(index=False))

    # Stage 5: Model Evaluation
    print("\n" + "=" * 70)
    print("STEP 4: MODEL EVALUATION ON TEST DATA")
    print("=" * 70)
    metrics, y_pred = evaluate_model(model, X_train, y_train, X_test, y_test)
    print(f"Mean Absolute Error (MAE):       {metrics['mae']:.4f}  (approx. ${metrics['mae_usd']:,.2f})")
    print(f"Mean Squared Error (MSE):        {metrics['mse']:.4f}")
    print(f"Root Mean Squared Error (RMSE):  {metrics['rmse']:.4f}  (approx. ${metrics['rmse_usd']:,.2f})")
    print(f"R² Score (Test Set):             {metrics['r2_score']:.4f}  ({metrics['r2_score'] * 100:.2f}% variance explained)")
    print(f"R² Score (Training Set):         {metrics['train_r2_score']:.4f}  ({metrics['train_r2_score'] * 100:.2f}% variance explained)")

    # Simple interpretation note
    print("\nInterpretation:")
    if abs(metrics["train_r2_score"] - metrics["r2_score"]) < 0.05:
        print("  - Training and testing R² are very close, so there is no major overfitting.")
    print(
        f"  - On average, predictions differ from actual median house values by about "
        f"${metrics['mae_usd']:,.0f} (MAE)."
    )
    print(
        f"  - The model explains {metrics['r2_score'] * 100:.1f}% of the variation in house "
        "values using a straight-line (linear) equation."
    )

    # Stage 6: Performance Visualizations & Save Artifacts
    print("\n[Stage 5/6] Generating Model Performance graphs...")
    perf_paths = save_performance_graphs(X_test, y_test, y_pred, GRAPHS_DIR)
    for p in perf_paths:
        print(f"  Saved: {p.name}")

    print("\n[Stage 6/6] Saving trained model and evaluation artifacts...")
    save_artifacts(model, metrics, summary, coef_df)
    print(f"  Model saved to:        {MODEL_PATH}")
    print(f"  Metrics saved to:      {METRICS_PATH}")
    print(f"  Coefficients saved to: {COEFFICIENTS_PATH}")
    print(f"  Graphs directory:      {GRAPHS_DIR}")

    # Verification prediction on default/sample values
    print("\n" + "=" * 70)
    print("SAMPLE PREDICTION VERIFICATION")
    print("=" * 70)
    sample_input = {name: FEATURE_INFO[name]["default"] for name in FEATURE_NAMES}
    sample_result = predict_house_value(model, sample_input)
    print("Sample input (approximate dataset averages):")
    for name, val in sample_input.items():
        print(f"  {name:12s}: {val}")
    print(f"\nPredicted output (units of $100,000): {sample_result['predicted_units']:.4f}")
    print(f"Estimated Median House Value:         ${sample_result['predicted_usd_display']:,.2f}")
    print(
        "\nNote: First test record comparison:"
        f"\n  Actual:    {y_test.iloc[0]:.4f} (${y_test.iloc[0] * TARGET_SCALE_USD:,.2f})"
        f"\n  Predicted: {y_pred[0]:.4f} (${y_pred[0] * TARGET_SCALE_USD:,.2f})"
    )

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("Next step: Run `streamlit run app.py` to launch the interactive GUI.")
    print("=" * 70)


if __name__ == "__main__":
    main()
