# CodeAlpha Data Science Internship — All 4 Tasks

This folder contains complete, runnable Python solutions for all 4 Data Science tasks listed in **Data Science Tasks & Instructions — CodeAlpha M1.pdf** (CodeAlpha requires completing any **2 or 3** of the 4 tasks).

Each subfolder is structured to match CodeAlpha's recommended GitHub repository naming convention (`CodeAlpha_ProjectName`).

## Tasks & Results

| Task | Folder | Dataset | Key Highlight |
|---|---|---|---|
| 1. Iris Flower Classification | `CodeAlpha_IrisFlowerClassification/` | `Iris.csv` (from `sklearn.datasets.load_iris()`, 150 rows) | Logistic Regression, KNN, and Decision Tree hit **93.3% test accuracy** (KNN top CV: **96.7%**) |
| 2. Unemployment Analysis | `CodeAlpha_UnemploymentAnalysis/` | `Unemployment_in_India.csv` (768 raw -> 740 cleaned rows) | Avg rate jumped from **9.51%** pre-COVID to **24.26%** in Apr–May 2020 (peak **24.88%** in May 2020) |
| 3. Car Price Prediction | `CodeAlpha_CarPricePrediction/` | `car_data.csv` (301 raw -> 299 cleaned rows) | Decision Tree top single-split (**R² = 0.7920**); Gradient Boosting top 5-fold CV (**R² = 0.8978**) |
| 4. Sales Prediction | `CodeAlpha_SalesPrediction/` | `Advertising.csv` (200 rows) | Random Forest achieved **R² = 0.9818**; Linear Regression **R² = 0.8994** (Radio & TV drive sales; Newspaper ≈ 0) |

## How to Run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn

python3 CodeAlpha_IrisFlowerClassification/iris_classification.py
python3 CodeAlpha_UnemploymentAnalysis/unemployment_analysis.py
python3 CodeAlpha_CarPricePrediction/car_price_prediction.py
python3 CodeAlpha_SalesPrediction/sales_prediction.py
```

Each script saves charts (`.png`) and result tables (`.csv`) inside its own `outputs/` folder.

## CodeAlpha Submission Checklist (from PDF)

1. Share your internship status on **LinkedIn**, tagging **@CodeAlpha**.
2. Upload your chosen projects (minimum **2 or 3**) to **GitHub** named `CodeAlpha_ProjectName`.
3. Post a short **video explanation** on LinkedIn with the GitHub repository link.
4. Submit through the official **Submission Form** shared in your WhatsApp group.

## Dataset Sources

The PDF links directly to Kaggle datasets:
- Task 1: https://www.kaggle.com/datasets/saurabh00007/iriscsv (generated locally from `sklearn.datasets.load_iris()`)
- Task 2: https://www.kaggle.com/datasets/gokulrajkmv/unemployment-in-india (fetched via public GitHub mirror)
- Task 3: https://www.kaggle.com/datasets/vijayaadithyanvg/car-price-predictionused-cars (fetched via public GitHub mirror)
- Task 4: https://www.kaggle.com/datasets/bumba5341/advertisingcsv (fetched via public GitHub mirror)
