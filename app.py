"""
Boston House Price Prediction - Streamlit app
Run with:  streamlit run app.py

Files expected in the same folder (all created by Boston_model_build.ipynb):
    Boston_House_Price_Model.pkl   -> the trained model (a scikit-learn Pipeline / ensemble)
    model_info.json               -> model name, scores and input ranges
    model_comparison.csv          -> scores of every model that was tried
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).parent

st.set_page_config(page_title="Boston House Price Prediction", page_icon="🏠", layout="centered")


# ----------------------------------------------------------------------------
# Loading (cached)
# @st.cache_resource keeps the model in memory, so it is loaded once instead of
# on every click / widget change (Streamlit re-runs this script top-to-bottom
# on every interaction).
# ----------------------------------------------------------------------------
@st.cache_resource
def load_model():
    # joblib is used for saving AND loading (the old app saved with pickle and
    # loaded with joblib in another file - keep one tool for both).
    return joblib.load(BASE_DIR / "Boston_House_Price_Model.pkl")


@st.cache_data
def load_info():
    path = BASE_DIR / "model_info.json"
    return json.loads(path.read_text()) if path.exists() else None


@st.cache_data
def load_comparison():
    path = BASE_DIR / "model_comparison.csv"
    return pd.read_csv(path) if path.exists() else None


model = load_model()
info = load_info()
comparison = load_comparison()

# Feature order MUST match the order used during training.
FEATURES = info["features"] if info else [
    "indus", "chas", "nox", "rm", "age", "dis", "rad", "tax", "ptratio", "lstat"
]

# Example row (row #2 of the dataset, real MEDV = 21.6) used as default values
DEFAULTS = {"indus": 7.07, "chas": 0, "nox": 0.469, "rm": 6.421, "age": 78.9,
            "dis": 4.967, "rad": 2, "tax": 242, "ptratio": 17.8, "lstat": 9.14}

HELP = {
    "indus": "Proportion of non-retail business acres per town",
    "chas": "Does the tract bound the Charles River? (1 = yes, 0 = no)",
    "nox": "Nitric-oxide concentration (parts per 10 million) - an air-pollution measure",
    "rm": "Average number of rooms per dwelling",
    "age": "% of owner-occupied units built before 1940",
    "dis": "Weighted distance to five Boston employment centres",
    "rad": "Index of accessibility to radial highways (1-24)",
    "tax": "Property-tax rate per $10,000",
    "ptratio": "Pupil-teacher ratio by town",
    "lstat": "% lower-status population",
}


def stat(feature, key):
    """min / max / median of a feature in the training data (fallback if no json)."""
    return info["feature_stats"][feature][key] if info else None


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
st.title("Boston House Price Prediction")
if info:
    st.caption(f"Model: **{info['model_name']}**  |  Test R²: **{info['test_r2']:.3f}**  |  "
               f"Typical error (MAE): **${info['test_mae'] * 1000:,.0f}**")

tab_predict, tab_models = st.tabs(["Predict", "Model Comparison"])

# ------------------------------- Predict tab --------------------------------
with tab_predict:
    st.write("Enter the neighbourhood details below:")
    col1, col2 = st.columns(2)
    values, warnings_out = {}, []

    for i, feat in enumerate(FEATURES):
        box = col1 if i % 2 == 0 else col2
        with box:
            if feat == "chas":
                values[feat] = st.selectbox("CHAS (river)", [0, 1], index=DEFAULTS["chas"],
                                            help=HELP[feat], format_func=lambda v: "1 - Yes" if v else "0 - No")
            elif feat in ("rad", "tax"):                       # whole-number features
                values[feat] = st.number_input(feat.upper(), value=int(DEFAULTS[feat]), step=1,
                                               min_value=0, help=HELP[feat])
            else:
                values[feat] = st.number_input(feat.upper(), value=float(DEFAULTS[feat]),
                                               min_value=0.0, format="%.3f", help=HELP[feat])

        # Tree models cannot extrapolate beyond the training data -> warn the user.
        if info and feat != "chas":
            lo, hi = stat(feat, "min"), stat(feat, "max")
            if not (lo <= values[feat] <= hi):
                warnings_out.append(f"**{feat.upper()}** = {values[feat]} is outside the training range "
                                    f"({lo:g} - {hi:g})")

    if warnings_out:
        st.warning("Some inputs are outside the data the model was trained on, so the prediction may be "
                   "unreliable:\n\n- " + "\n- ".join(warnings_out))

    if st.button("Predict House Price", type="primary"):
        # One-row DataFrame with the same column names/order as training.
        input_data = pd.DataFrame([values])[FEATURES]
        prediction = float(model.predict(input_data)[0])

        st.success(f"Predicted MEDV: **{prediction:.2f}**  (≈ **${prediction * 1000:,.0f}**)")
        if info:
            mae = info["test_mae"]
            st.info(f"Likely range (± typical error): ${max(prediction - mae, 0) * 1000:,.0f} "
                    f"- ${(prediction + mae) * 1000:,.0f}")
        st.caption("MEDV = median home value in $1000s (1970s Boston data, so not today's prices).")

# --------------------------- Model Comparison tab ---------------------------
with tab_models:
    if comparison is None:
        st.info("Run `Boston_model_build.ipynb` to create `model_comparison.csv`.")
    else:
        st.write("Every model was compared with 5-fold cross-validation on the training set, "
                 "then scored once on a held-out test set. The best model (lowest CV RMSE) is deployed.")
        st.dataframe(comparison.round(3), use_container_width=True, hide_index=True)
        st.bar_chart(comparison.set_index("Model")["Test_R2"].sort_values(), horizontal=True)
        st.caption("RMSE / MAE are in $1000s. Train R² far above CV R² indicates over-fitting.")
