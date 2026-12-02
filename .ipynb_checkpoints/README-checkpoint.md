# Dragon Real Estate - Price Predictor

An end-to-end Machine Learning regression project built with Scikit-Learn to predict median housing prices (`MEDV`, in `$1,000s`) across Boston neighborhoods using property, socioeconomic, and environmental attributes, complete with an interactive Streamlit dashboard (`app.py`).

## Project Overview

This project demonstrates a structured, leak-free tabular ML workflow—from exploratory data analysis and stratified splitting to preprocessing pipelines, multi-model cross-validation, hyperparameter tuning, error analysis, model bundling, and interactive web deployment.

### Key Highlights

- **Stratified Train/Test Split:** `StratifiedShuffleSplit` on `CHAS` (Charles River dummy variable) to preserve class distribution across `404` training rows and `102` test rows.
- **Domain Feature Engineering:** Created `TAXRM = TAX / RM` (property tax per room) to capture property-value density, showing a strong negative correlation with `MEDV`.
- **Leak-Free Preprocessing Pipeline:** Built a `sklearn.pipeline.Pipeline` combining `SimpleImputer(strategy="median")` and `StandardScaler()`.
- **Multi-Model 10-Fold Cross-Validation:** Evaluated `LinearRegression`, `DecisionTreeRegressor`, and `RandomForestRegressor` across RMSE, MAE, and $R^2$.
- **Hyperparameter Tuning:** Used `RandomizedSearchCV` (`n_iter=25`, 10-fold CV) to tune `RandomForestRegressor` hyperparameters (`n_estimators`, `max_features`, `max_depth`, `min_samples_split`, `min_samples_leaf`).
- **Model Explainability & Error Analysis:** Inspected top predictive features (`LSTAT`, `RM`, `TAXRM`, etc.) and analyzed largest absolute prediction errors on the unseen test set.
- **Reusable Inference Bundle:** Saved the fitted preprocessing pipeline, tuned model, and expected feature schema together in `dragon_bundle.joblib` (alongside `Dragon.joblib`) for direct inference on raw input DataFrames.
- **Interactive Streamlit Dashboard (`app.py`):** Provides custom/median inputs, quick-fill from dataset rows with actual `MEDV` comparison, live house price prediction (`MEDV` in `$1,000s` and total `$`), auto-calculated `TAXRM`, top feature importances chart, and holdout test performance summary.

---

## Dataset Summary

- **Source:** UCI / Boston Housing dataset (`data.csv` / `Data.csv`, schema documented in `housing.names`)
- **Shape:** `506` rows $\times$ `14` columns (`13` original features + `1` target `MEDV`)
- **Missing Values:** `5` missing entries in `RM` handled inside the preprocessing pipeline via median imputation

| Feature | Description |
| :--- | :--- |
| `CRIM` | Per capita crime rate by town |
| `ZN` | Proportion of residential land zoned for lots over `25,000` sq.ft. |
| `INDUS` | Proportion of non-retail business acres per town |
| `CHAS` | Charles River dummy variable (`1` if tract bounds river; `0` otherwise) |
| `NOX` | Nitric oxides concentration (parts per 10 million) |
| `RM` | Average number of rooms per dwelling |
| `AGE` | Proportion of owner-occupied units built prior to `1940` |
| `DIS` | Weighted distances to five Boston employment centres |
| `RAD` | Index of accessibility to radial highways |
| `TAX` | Full-value property-tax rate per `$10,000` |
| `PTRATIO` | Pupil-teacher ratio by town |
| `B` | `1000(B_k - 0.63)^2` where $B_k$ is the proportion of Black residents by town |
| `LSTAT` | Percentage lower status of the population |
| `TAXRM` | Engineered feature: property tax per room (`TAX / RM`) |
| `MEDV` | **Target:** Median value of owner-occupied homes in `$1,000s` |

---

## Model Evaluation & Workflow

1. **Baseline Model Comparison (10-Fold CV):**
   - `LinearRegression` — linear baseline across RMSE, MAE, and $R^2$
   - `DecisionTreeRegressor(random_state=42)` — non-linear baseline (prone to higher variance)
   - `RandomForestRegressor(random_state=42)` — strong ensemble baseline (`CV RMSE ≈ 3.3800`, unseen test `RMSE ≈ 2.9529` before tuning)
2. **Hyperparameter Optimization:** Tuned `RandomForestRegressor` with `RandomizedSearchCV` (`cv=10`, `scoring="neg_mean_squared_error"`).
3. **Final Holdout Test Evaluation (`102` samples):** Evaluated final model on `X_test` (`Test RMSE ≈ 2.9362`, `Test MAE ≈ 2.0877`, `Test R² ≈ 0.8781`), followed by feature importance ranking and top-5 error inspection.

---

## Repository Structure

```text
├── Dragon Real Estate.ipynb   # Main end-to-end ML workflow notebook
├── app.py                     # Interactive Streamlit dashboard for live predictions
├── Data.csv                   # Housing dataset (506 rows, 14 columns)
├── housing.names              # Original dataset attribute documentation
├── Dragon.joblib              # Saved RandomForestRegressor model artifact
├── dragon_bundle.joblib       # Saved dictionary: {pipeline, model, features}
└── README.md                  # Project documentation
```

---

## Quickstart & Inference

### 1. Install Dependencies

```bash
pip install numpy pandas matplotlib scikit-learn joblib streamlit jupyter
```

### 2. Run the Streamlit Dashboard

```bash
streamlit run app.py
```

### 3. Run the Notebook

```bash
jupyter notebook "Dragon Real Estate.ipynb"
```

### 4. Predict on New Data Using `dragon_bundle.joblib`

```python
import pandas as pd
from joblib import load

bundle = load("dragon_bundle.joblib")

def predict_house_price(raw_df: pd.DataFrame):
    df = raw_df.copy()
    if "TAXRM" not in df.columns and {"TAX", "RM"}.issubset(df.columns):
        df["TAXRM"] = df["TAX"] / df["RM"]
    df = df[bundle["features"]]
    prepared = bundle["pipeline"].transform(df)
    return bundle["model"].predict(prepared)

# Example: load sample rows without target column
sample_df = pd.read_csv("Data.csv").drop(columns=["MEDV"]).iloc[:3]
predictions = predict_house_price(sample_df)
print("Predicted MEDV ($1,000s):", predictions)
```

---

## Tech Stack

- **Language:** Python 3
- **Data Manipulation:** NumPy, Pandas
- **Visualization:** Matplotlib
- **Machine Learning & Serialization:** Scikit-Learn, Joblib
- **Interactive Dashboard:** Streamlit