# 🏠 Boston House Price Prediction

An end-to-end machine learning project that predicts the **median value of owner-occupied homes** (`medv`, in $1000s) for Boston neighbourhoods, deployed as an interactive **Streamlit** web app.

---

## 🚀 Live Demo

> 🔗 **Live App:** `(https://bostonhousedata.streamlit.app/)`
>
> Example: `https://your-app-name.streamlit.app`

<!-- Optional: add a screenshot after deploying
![App Screenshot](screenshots/app.png)
-->

---

## 📌 Project Overview

| Item | Details |
|---|---|
| **Problem type** | Supervised learning, regression |
| **Target** | `medv` – median home value ($1000s) |
| **Features (10)** | `indus, chas, nox, rm, age, dis, rad, tax, ptratio, lstat` |
| **Data** | `boston_data.csv` – 333 rows, no missing values, no duplicates |
| **Final model** | Tuned **Gradient Boosting Regressor** |
| **Tools** | Python, pandas, NumPy, scikit-learn, (optional) XGBoost, matplotlib, seaborn, Streamlit, joblib |

---

## 📊 Results

Selected by **5-fold cross-validation** on the training set (266 rows); the test set (67 rows) was used once at the end.

| Metric | Cross-validation | Test set |
|---|---|---|
| RMSE ($1000s) | 3.09 | 2.64 |
| MAE ($1000s) | – | 1.96 |
| R² | 0.88 | 0.92 |

- Typical prediction error is about **$2,000** (1970s dollars).
- The linear baseline reaches only R² ≈ 0.73 on the test set, so the data is clearly non-linear.
- Most important features: **`lstat`** (by far), then **`rm`**, then **`dis`**.

---

## 🤖 Models Compared

| Family | Algorithms |
|---|---|
| Linear | Linear Regression, Ridge, Lasso, ElasticNet, Polynomial Ridge |
| Distance / kernel | KNN, SVR (RBF) |
| Tree | Decision Tree |
| Bagging ensembles | Bagging, Random Forest, Extra Trees |
| Boosting ensembles | AdaBoost, Gradient Boosting, HistGradientBoosting, XGBoost (optional) |
| Meta-ensembles | Voting Regressor, Stacking Regressor |

Strongest models were tuned with `RandomizedSearchCV` (40 iterations × 5 folds). The winner is chosen by **lowest CV RMSE**, then refit on all data and saved.

---

## 🔄 Workflow

```
Raw CSV → drop ID → train/test split → 5-fold CV on 14 baselines
→ hyperparameter tuning → Voting + Stacking → pick best (CV only)
→ refit on all data → save model → Streamlit app
```

**Data-cleaning note:** the original outlier-removal loop deleted every `chas = 1` row and every house above 33.4, so the final pipeline trains on the **raw data** (with `ID` dropped) and keeps all rows.

---

## 📁 Project Structure

```
├── app.py                         # Streamlit web app
├── Boston_model_build.ipynb       # Full training pipeline (models, tuning, ensembles, save)
├── BOSTON_EDA.ipynb               # Exploratory data analysis
├── prediction.ipynb               # Load saved model and predict (single + batch)
├── boston_data.csv                # Raw dataset
├── Boston_Cleaned_Data.csv        # Old over-cleaned data (no longer used)
├── Boston_House_Price_Model.pkl   # Trained model (created by the notebook)
├── model_info.json                # Model name, scores, feature list and ranges (used by the app)
├── model_comparison.csv           # Scores of all models (shown in the app)
├── requirements.txt               # Dependencies
└── README.md
```

---

## ⚙️ Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

# 2. (Recommended) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) retrain – regenerates the .pkl, model_info.json, model_comparison.csv
jupyter notebook Boston_model_build.ipynb

# 5. Launch the app
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

> ⚠️ A saved `.pkl` only loads reliably with the **same scikit-learn version** that created it. If you see a version warning or error, re-run `Boston_model_build.ipynb` to regenerate the model.

---

## ☁️ Deploy on Streamlit Community Cloud

1. Push all project files (including `Boston_House_Price_Model.pkl`, `model_info.json`, `model_comparison.csv`) to a public GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, choose your repository and branch, and set the main file to `app.py`.
4. Click **Deploy**, then paste the generated URL into the **Live Demo** section above.

---

## 🧪 Using the App

1. Enter the 10 neighbourhood values (defaults are provided; hover the `?` icons for meanings).
2. Click **Predict House Price** to get the predicted `medv` in $1000s and in dollars, plus a ± typical-error range.
3. A warning appears if an input is outside the range the model was trained on.
4. The **Model Comparison** tab shows the scores of all models tried.

---

## 📖 Feature Dictionary

| Feature | Description |
|---|---|
| `indus` | Share of non-retail business acres per town |
| `chas` | Charles River dummy (1 = tract bounds the river) |
| `nox` | Nitric-oxide concentration (air pollution) |
| `rm` | Average number of rooms per dwelling |
| `age` | % of owner-occupied units built before 1940 |
| `dis` | Weighted distance to five Boston employment centres |
| `rad` | Index of accessibility to radial highways |
| `tax` | Property-tax rate per $10,000 |
| `ptratio` | Pupil-teacher ratio |
| `lstat` | % of lower-status population |
| `medv` | **Target** – median home value in $1000s |

---

## ⚠️ Limitations

- Based on 1970s Boston data, so predictions are **not current market prices**.
- Rows are neighbourhood averages, not individual houses.
- `medv` is capped at 50, and tree models cannot extrapolate outside the training range.
- Small dataset (333 rows), so scores carry some uncertainty.

---

## 🔮 Future Improvements

- Feature engineering (`rm²`, `lstat × rm`, `log(lstat)`) and a log-transformed target
- SHAP explanations in the app
- Nested cross-validation and Bayesian hyperparameter search
- REST API (FastAPI) with Docker, tests and CI

---

## 👤 Author

**Your Name** · [GitHub](https://github.com/your-username) · [LinkedIn](https://linkedin.com/in/your-profile)

## 📄 License

Add your preferred license (e.g. MIT) here.
