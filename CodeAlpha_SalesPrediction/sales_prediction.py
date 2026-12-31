"""
CodeAlpha Data Science - Task 4: Sales Prediction using Python
Goal: Predict product sales based on TV, Radio, and Newspaper advertising spend,
      measure how each channel impacts sales, and provide marketing takeaways.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "Advertising.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")


def main():
    # 1. Load & clean dataset
    df = pd.read_csv(DATA_PATH, index_col=0)
    print("=== TASK 4: SALES PREDICTION USING PYTHON ===")
    print(f"Dataset shape: {df.shape}")
    print("Missing values:\n", df.isnull().sum())
    print("Duplicate rows:", df.duplicated().sum())
    print("\nSummary statistics:\n", df.describe().round(2))

    # 2. Correlation analysis
    corr = df.corr()
    print("\nCorrelation with Sales:")
    for col, val in corr["Sales"].sort_values(ascending=False).items():
        print(f"  {col:10s}: {val:.4f}")

    # Plot spend vs sales for each advertising channel
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    colors = {"TV": "#4C78A8", "Radio": "#54A24B", "Newspaper": "#E45756"}
    for ax, channel in zip(axes, ["TV", "Radio", "Newspaper"]):
        sns.regplot(data=df, x=channel, y="Sales", ax=ax, color=colors[channel], scatter_kws={"alpha": 0.7})
        ax.set_title(f"{channel} vs Sales (r = {corr.loc[channel, 'Sales']:.2f})")
        ax.set_xlabel(f"{channel} Ad Spend ($ thousands)")
        ax.set_ylabel("Sales (thousands of units)")
    plt.suptitle("Relationship Between Advertising Spend and Sales", y=1.02, fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "ad_spend_vs_sales.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Correlation heatmap
    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="Blues", vmin=-1, vmax=1)
    plt.title("Correlation Matrix — Advertising & Sales")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "correlation_matrix.png"), dpi=150)
    plt.close()

    # 3. Train/test split
    X = df[["TV", "Radio", "Newspaper"]]
    y = df["Sales"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 4. Fit & evaluate models (Full Linear Regression, TV+Radio Only, Random Forest)
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_preds = lr.predict(X_test)

    lr_tr = LinearRegression()
    lr_tr.fit(X_train[["TV", "Radio"]], y_train)
    lr_tr_preds = lr_tr.predict(X_test[["TV", "Radio"]])

    rf = RandomForestRegressor(n_estimators=200, random_state=42)
    rf.fit(X_train, y_train)
    rf_preds = rf.predict(X_test)

    print("\n--- Model Comparison ---")
    rows = []
    for name, preds in [
        ("Linear Regression (All 3)", lr_preds),
        ("Linear Regression (TV + Radio)", lr_tr_preds),
        ("Random Forest (All 3)", rf_preds),
    ]:
        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)
        rows.append({"Model": name, "MAE": round(mae, 3), "RMSE": round(rmse, 3), "R2 Score": round(r2, 4)})
        print(f"{name:32s} | MAE: {mae:.3f} | RMSE: {rmse:.3f} | R²: {r2:.4f}")

    pd.DataFrame(rows).to_csv(os.path.join(OUTPUT_DIR, "model_comparison.csv"), index=False)

    # 5. Interpret Linear Regression coefficients (advertising impact!)
    print("\n--- Linear Regression Equation (Sales in thousand units, Spend in $ thousands) ---")
    print(f"Intercept: {lr.intercept_:.4f}")
    for col, coef in zip(X.columns, lr.coef_):
        print(f"  {col:10s}: {coef:+.4f}  (+$10k spend -> {coef * 10:+.2f}k units, or {coef * 10000:+.0f} units if linear)")

    # Plot coefficient bar chart
    coef_series = pd.Series(lr.coef_, index=X.columns).sort_values(ascending=True)
    plt.figure(figsize=(6.5, 3.8))
    coef_series.plot(kind="barh", color=["#E45756", "#4C78A8", "#54A24B"])
    plt.axvline(0, color="gray", linewidth=0.8)
    plt.xlabel("Extra Sales (k units) per $1k Spent")
    plt.title("Estimated Sales Return per $1,000 Ad Spend (Linear Regression)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "channel_impact.png"), dpi=150)
    plt.close()

    # 6. Actual vs Predicted (comparing Linear Regression and Random Forest)
    plt.figure(figsize=(6.5, 5.5))
    plt.scatter(y_test, lr_preds, alpha=0.8, label=f"Linear Regression (R²={r2_score(y_test, lr_preds):.3f})", color="#4C78A8")
    plt.scatter(y_test, rf_preds, alpha=0.8, marker="^", label=f"Random Forest (R²={r2_score(y_test, rf_preds):.3f})", color="#54A24B")
    lims = [min(y_test.min(), lr_preds.min()), max(y_test.max(), lr_preds.max())]
    plt.plot(lims, lims, "r--", label="Perfect Prediction")
    plt.xlabel("Actual Sales (thousands of units)")
    plt.ylabel("Predicted Sales (thousands of units)")
    plt.title("Actual vs Predicted Sales")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "actual_vs_predicted.png"), dpi=150)
    plt.close()

    # 7. What-if marketing budget scenario ($150k total budget)
    scenarios = pd.DataFrame([
        {"Scenario": "Equal Split", "TV": 50, "Radio": 50, "Newspaper": 50},
        {"Scenario": "TV Heavy", "TV": 120, "Radio": 25, "Newspaper": 5},
        {"Scenario": "Balanced TV + Radio", "TV": 100, "Radio": 50, "Newspaper": 0},
        {"Scenario": "Newspaper Heavy", "TV": 20, "Radio": 20, "Newspaper": 110},
    ])
    feat_sc = scenarios[["TV", "Radio", "Newspaper"]]
    scenarios["Pred_Sales_LR"] = lr.predict(feat_sc).round(2)
    scenarios["Pred_Sales_RF"] = rf.predict(feat_sc).round(2)
    print("\n--- What-If Budget Scenarios ($150k Total Ad Spend) ---")
    print(scenarios.to_string(index=False))

    print(f"\nSaved plots and results to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
