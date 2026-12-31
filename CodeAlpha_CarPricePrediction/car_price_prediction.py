"""
CodeAlpha Data Science - Task 3: Car Price Prediction with Machine Learning
Goal: Predict the resale selling price of used cars (in lakhs INR) using
      features like showroom price, car age, kilometers driven, fuel type,
      seller type, transmission, and owner history.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "car_data.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")


def main():
    # 1. Load dataset
    df = pd.read_csv(DATA_PATH)
    print("=== TASK 3: CAR PRICE PREDICTION WITH ML ===")
    print(f"Raw dataset shape: {df.shape}")
    print("Missing values:\n", df.isnull().sum())
    print("Duplicate rows:", df.duplicated().sum())

    # Drop exact duplicates
    df = df.drop_duplicates().copy()
    print(f"Shape after dropping duplicates: {df.shape}")

    # 2. Feature Engineering
    # Note: dataset records range up to 2018, so reference year = max(Year) + 1 (2019)
    # Using a fixed dataset-relative year keeps Car_Age meaningful even years later.
    reference_year = int(df["Year"].max()) + 1
    df["Car_Age"] = reference_year - df["Year"]
    df["Brand"] = df["Car_Name"].str.split().str[0].str.lower()

    print(f"Year range: {df['Year'].min()} to {df['Year'].max()} (Car_Age relative to {reference_year})")
    print("\nSummary statistics:\n", df[["Selling_Price", "Present_Price", "Kms_Driven", "Car_Age", "Owner"]].describe().round(2))
    print("\nCategorical counts:")
    for col in ["Fuel_Type", "Seller_Type", "Transmission"]:
        print(f"  {col}: {df[col].value_counts().to_dict()}")

    # 3. Correlation heatmap (numeric features)
    num_cols = ["Selling_Price", "Present_Price", "Kms_Driven", "Car_Age", "Owner"]
    plt.figure(figsize=(6.5, 5))
    sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation Matrix of Numeric Car Features")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "correlation_matrix.png"), dpi=150)
    plt.close()

    # 4. Prepare features and target (no leakage: preprocessing inside Pipeline)
    feature_cols = ["Present_Price", "Kms_Driven", "Car_Age", "Owner", "Fuel_Type", "Seller_Type", "Transmission"]
    X = df[feature_cols]
    y = df["Selling_Price"]

    numeric_features = ["Present_Price", "Kms_Driven", "Car_Age", "Owner"]
    categorical_features = ["Fuel_Type", "Seller_Type", "Transmission"]

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), categorical_features),
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 5. Train & compare regression models
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=6, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=150, random_state=42),
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    print("\n--- Model Comparison ---")
    results = []
    best_name, best_pipe, best_r2 = None, None, -999.0
    for name, regressor in models.items():
        pipe = Pipeline([
            ("prep", preprocessor),
            ("model", regressor),
        ])
        pipe.fit(X_train, y_train)
        cv_r2 = cross_val_score(pipe, X, y, cv=kf, scoring="r2").mean()
        preds = pipe.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)
        results.append({
            "Model": name,
            "MAE (lakhs)": round(mae, 3),
            "RMSE (lakhs)": round(rmse, 3),
            "Test R2": round(r2, 4),
            "CV R2 (5-fold)": round(cv_r2, 4),
        })
        print(f"{name:20s} | MAE: {mae:.3f} | RMSE: {rmse:.3f} | Test R²: {r2:.4f} | CV R²: {cv_r2:.4f}")
        if r2 > best_r2:
            best_r2 = r2
            best_name = name
            best_pipe = pipe

    results_df = pd.DataFrame(results).sort_values("Test R2", ascending=False)
    results_df.to_csv(os.path.join(OUTPUT_DIR, "model_comparison.csv"), index=False)

    print(f"\nBest Model on Test Split: {best_name} (Test R² = {best_r2:.4f})")

    # 6. Plot Actual vs Predicted for best model
    best_preds = best_pipe.predict(X_test)
    plt.figure(figsize=(6.5, 5.5))
    plt.scatter(y_test, best_preds, alpha=0.8, color="#4C78A8", edgecolors="white", s=60)
    min_val = min(y_test.min(), best_preds.min())
    max_val = max(y_test.max(), best_preds.max())
    plt.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.8, label="Perfect Prediction")
    plt.xlabel("Actual Selling Price (lakhs INR)")
    plt.ylabel("Predicted Selling Price (lakhs INR)")
    plt.title(f"Actual vs Predicted Car Price — {best_name} (R²={best_r2:.3f})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "actual_vs_predicted.png"), dpi=150)
    plt.close()

    # 7. Feature Importance (from Random Forest for clear interpretation)
    rf_pipe = Pipeline([
        ("prep", preprocessor),
        ("model", RandomForestRegressor(n_estimators=200, random_state=42)),
    ])
    rf_pipe.fit(X_train, y_train)
    cat_names = list(rf_pipe.named_steps["prep"].named_transformers_["cat"].get_feature_names_out(categorical_features))
    all_feat_names = numeric_features + cat_names
    importances = pd.Series(rf_pipe.named_steps["model"].feature_importances_, index=all_feat_names).sort_values(ascending=True)

    print("\nFeature Importances (Random Forest):")
    for feat, val in importances.sort_values(ascending=False).items():
        print(f"  {feat:28s}: {val:.4f}")

    plt.figure(figsize=(8, 4.8))
    importances.plot(kind="barh", color="#F58518")
    plt.xlabel("Importance")
    plt.title("Feature Importance for Used Car Price (Random Forest)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "feature_importance.png"), dpi=150)
    plt.close()

    # 8. Example prediction for a hypothetical used car
    sample_car = pd.DataFrame([{
        "Present_Price": 8.5,
        "Kms_Driven": 30000,
        "Car_Age": 4,
        "Owner": 0,
        "Fuel_Type": "Petrol",
        "Seller_Type": "Dealer",
        "Transmission": "Manual",
    }])
    pred_price = best_pipe.predict(sample_car)[0]
    print(f"\nSample Prediction (Present=8.5L, 30k km, 4 yrs old, Petrol, Dealer, Manual): ₹{pred_price:.2f} lakhs")
    print(f"Saved plots and results to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
