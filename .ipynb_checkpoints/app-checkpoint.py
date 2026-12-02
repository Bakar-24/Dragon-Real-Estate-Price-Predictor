import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Dragon Real Estate - Price Predictor",
    page_icon="🏠",
    layout="wide",
)

BUNDLE_PATH = "dragon_bundle.joblib"
DATA_PATH = "Data.csv"


@st.cache_resource
def load_bundle(path: str):
    return joblib.load(path)


@st.cache_data
def load_dataset(path: str):
    return pd.read_csv(path)


st.title("🏠 Dragon Real Estate — Price Predictor Dashboard")
st.caption(
    "Interactive inference & model insights built on the tuned RandomForestRegressor pipeline (`dragon_bundle.joblib`)."
)

try:
    bundle = load_bundle(BUNDLE_PATH)
except FileNotFoundError:
    st.error(f"`{BUNDLE_PATH}` nahi mili. Pehle notebook run karke `dragon_bundle.joblib` save karein.")
    st.stop()

pipeline = bundle["pipeline"]
model = bundle["model"]
expected_features = bundle["features"]

df_raw = load_dataset(DATA_PATH) if pd.io.common.file_exists(DATA_PATH) else None

# Sidebar inputs
st.sidebar.header("Property & Neighborhood Inputs")

if df_raw is not None:
    sample_idx = st.sidebar.selectbox(
        "Quick-fill from dataset row (optional)",
        options=["Custom / Median Values"] + [f"Row #{i} (Actual MEDV: ${df_raw.loc[i, 'MEDV']*1000:,.0f})" for i in range(min(50, len(df_raw)))],
    )
else:
    sample_idx = "Custom / Median Values"


def default_val(col: str, fallback: float) -> float:
    if sample_idx != "Custom / Median Values" and df_raw is not None:
        r_idx = int(sample_idx.split("#")[1].split(" ")[0])
        if col in df_raw.columns and pd.notna(df_raw.loc[r_idx, col]):
            return float(df_raw.loc[r_idx, col])
    if df_raw is not None and col in df_raw.columns:
        med = df_raw[col].median()
        if pd.notna(med):
            return float(med)
    return float(fallback)


col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Key Pricing Drivers")
    rm = st.number_input("RM (Avg. rooms per dwelling)", min_value=3.0, max_value=10.0, value=default_val("RM", 6.21), step=0.05)
    lstat = st.number_input("LSTAT (% lower status population)", min_value=1.0, max_value=40.0, value=default_val("LSTAT", 11.36), step=0.1)
    tax = st.number_input("TAX (Property tax per $10,000)", min_value=150.0, max_value=750.0, value=default_val("TAX", 330.0), step=5.0)
    crim = st.number_input("CRIM (Per capita crime rate)", min_value=0.0, max_value=100.0, value=default_val("CRIM", 0.25), step=0.05)
    dis = st.number_input("DIS (Weighted distance to employment)", min_value=1.0, max_value=13.0, value=default_val("DIS", 3.21), step=0.1)

with col2:
    st.subheader("Environment & Zoning")
    nox = st.number_input("NOX (Nitric oxides concentration)", min_value=0.35, max_value=0.90, value=default_val("NOX", 0.54), step=0.01)
    age = st.number_input("AGE (% units built pre-1940)", min_value=2.0, max_value=100.0, value=default_val("AGE", 77.5), step=1.0)
    zn = st.number_input("ZN (% residential land >25k sq.ft.)", min_value=0.0, max_value=100.0, value=default_val("ZN", 0.0), step=1.0)
    indus = st.number_input("INDUS (% non-retail business acres)", min_value=0.4, max_value=28.0, value=default_val("INDUS", 9.69), step=0.2)
    chas = st.selectbox("CHAS (Bounds Charles River?)", options=[0, 1], index=int(default_val("CHAS", 0.0)) in [1, 1.0] and 1 or 0)

with col3:
    st.subheader("Access, Schools & Demographics")
    rad = st.number_input("RAD (Accessibility to radial highways)", min_value=1, max_value=24, value=int(default_val("RAD", 5.0)), step=1)
    ptratio = st.number_input("PTRATIO (Pupil-teacher ratio)", min_value=12.0, max_value=23.0, value=default_val("PTRATIO", 19.05), step=0.1)
    b = st.number_input("B (1000(Bk - 0.63)^2 index)", min_value=0.0, max_value=400.0, value=default_val("B", 391.44), step=1.0)

    taxrm = tax / rm if rm > 0 else 0.0
    st.metric("Engineered TAXRM (TAX / RM)", f"{taxrm:.2f}")

input_row = pd.DataFrame([{
    "CRIM": crim,
    "ZN": zn,
    "INDUS": indus,
    "CHAS": chas,
    "NOX": nox,
    "RM": rm,
    "AGE": age,
    "DIS": dis,
    "RAD": rad,
    "TAX": tax,
    "PTRATIO": ptratio,
    "B": b,
    "LSTAT": lstat,
    "TAXRM": taxrm,
}])[expected_features]

st.divider()

if st.button("🔮 Predict House Price", type="primary"):
    prepared = pipeline.transform(input_row)
    pred_medv = float(model.predict(prepared)[0])
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted MEDV ($1,000s)", f"{pred_medv:.2f}")
    m2.metric("Estimated Home Value", f"${pred_medv * 1000:,.0f}")
    m3.metric("Model Test R²", "0.8781")

st.divider()

# Model Summary & Feature Importance
c_left, c_right = st.columns([1.2, 1])

with c_left:
    st.subheader("Top Feature Importances")
    if hasattr(model, "feature_importances_"):
        imp_series = (
            pd.Series(model.feature_importances_, index=expected_features)
            .sort_values(ascending=False)
            .head(8)
        )
        st.bar_chart(imp_series)

with c_right:
    st.subheader("Holdout Test Performance (102 Rows)")
    st.markdown("""
- **Tuned RandomForestRegressor:** `n_estimators=200`, `max_depth=20`, `max_features=None`
- **Test RMSE:** `2.9362` (`$1,000s`)
- **Test MAE:** `2.0877` (`$1,000s`)
- **Test R²:** `0.8781`
- **10-Fold CV RMSE (Baseline RF):** `3.3800` (`± 0.7605`)
""")