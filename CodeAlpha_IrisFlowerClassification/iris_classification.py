"""
CodeAlpha Data Science - Task 1: Iris Flower Classification
Goal: Predict the species of an Iris flower (setosa, versicolor, virginica)
      from its sepal and petal measurements using Machine Learning.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Iris.csv")
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")


def main():
    # 1. Load dataset using scikit-learn and save a local CSV copy
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    df["species"] = df["target"].map(dict(enumerate(iris.target_names)))
    df.to_csv(DATA_PATH, index=False)

    print("=== TASK 1: IRIS FLOWER CLASSIFICATION ===")
    print(f"Dataset shape: {df.shape}")
    print("\nMissing values:\n", df.isnull().sum())
    print("\nDuplicate rows:", df.duplicated().sum())
    print("\nClass counts:\n", df["species"].value_counts())
    print("\nSummary statistics:\n", df[iris.feature_names].describe().round(2))

    # 2. Exploratory Data Analysis (EDA) plot
    pair_plot = sns.pairplot(
        df[iris.feature_names + ["species"]],
        hue="species",
        palette="Set2",
        diag_kind="kde",
    )
    pair_plot.fig.suptitle("Iris Measurements by Species", y=1.02, fontsize=14)
    pair_plot.savefig(os.path.join(OUTPUT_DIR, "iris_pairplot.png"), dpi=150, bbox_inches="tight")
    plt.close("all")

    # 3. Split data into training (80%) and testing (20%) sets
    X = df[iris.feature_names]
    y = df["species"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 4. Compare 4 beginner-friendly classification models
    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=200, random_state=42)),
        ]),
        "K-Nearest Neighbors (k=5)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=5)),
        ]),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    }

    print("\n--- Model Comparison ---")
    results = []
    best_name, best_model, best_acc = None, None, -1.0
    for name, model in models.items():
        cv_scores = cross_val_score(model, X_train, y_train, cv=5)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        test_acc = accuracy_score(y_test, preds)
        results.append({
            "Model": name,
            "CV Mean Accuracy": round(cv_scores.mean(), 4),
            "Test Accuracy": round(test_acc, 4),
        })
        print(f"{name:28s} | CV Acc: {cv_scores.mean():.4f} | Test Acc: {test_acc:.4f}")
        if test_acc > best_acc:
            best_acc = test_acc
            best_name = name
            best_model = model

    results_df = pd.DataFrame(results).sort_values(
        by=["Test Accuracy", "CV Mean Accuracy"], ascending=False
    )
    results_df.to_csv(os.path.join(OUTPUT_DIR, "model_comparison.csv"), index=False)

    # Plot model comparison
    plt.figure(figsize=(8, 4.5))
    plot_df = results_df.melt(id_vars="Model", var_name="Metric", value_name="Accuracy")
    sns.barplot(data=plot_df, x="Accuracy", y="Model", hue="Metric", palette="Blues_d")
    plt.xlim(0.85, 1.02)
    plt.title("Iris Classification Model Accuracy Comparison")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "model_comparison.png"), dpi=150)
    plt.close()

    # 5. Detailed evaluation for the best model
    print(f"\nBest Model: {best_name} (Test Accuracy = {best_acc:.4f})")
    best_preds = best_model.predict(X_test)
    print("\nClassification Report:")
    print(classification_report(y_test, best_preds))

    cm = confusion_matrix(y_test, best_preds, labels=iris.target_names)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=iris.target_names,
        yticklabels=iris.target_names,
    )
    plt.xlabel("Predicted Species")
    plt.ylabel("Actual Species")
    plt.title(f"Confusion Matrix — {best_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=150)
    plt.close()

    # Feature importance using Random Forest
    rf_model = models["Random Forest"]
    importances = pd.Series(rf_model.feature_importances_, index=iris.feature_names).sort_values(ascending=True)
    print("\nRandom Forest Feature Importances:")
    for feat, val in importances.sort_values(ascending=False).items():
        print(f"  {feat:20s}: {val:.4f}")

    plt.figure(figsize=(7, 4))
    importances.plot(kind="barh", color="#4C78A8")
    plt.xlabel("Importance")
    plt.title("Feature Importance (Random Forest)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "feature_importance.png"), dpi=150)
    plt.close()

    # 6. Example prediction on new flower measurements
    sample_flowers = pd.DataFrame(
        [
            [5.1, 3.5, 1.4, 0.2],  # Typical setosa
            [6.0, 2.7, 4.5, 1.5],  # Typical versicolor
            [6.7, 3.1, 5.6, 2.4],  # Typical virginica
        ],
        columns=iris.feature_names,
    )
    sample_preds = best_model.predict(sample_flowers)
    print("\nSample Predictions:")
    for row, pred in zip(sample_flowers.values, sample_preds):
        print(f"  Measurements {list(row)} -> Predicted: {pred}")

    print(f"\nSaved plots and results to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
