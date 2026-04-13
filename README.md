# 📉 Customer Churn Prediction

> A full end-to-end machine learning pipeline to identify customers at risk of churning — enabling proactive retention strategies that protect business revenue.

---

## 🔍 Problem Statement

### What problem are we solving?

**Customer churn** — when a customer stops doing business with a company — is one of the most costly challenges in any subscription-based or service business. Acquiring a new customer costs **5–7× more** than retaining an existing one.

This project builds a **binary classification system** that predicts whether a customer is likely to churn based on their behavioral and demographic attributes, giving businesses the power to intervene *before* the customer leaves.

### Who is affected?

- **Telecom, SaaS, and subscription companies** losing revenue silently each month
- **Customer success teams** with no data-driven signal on who to prioritize
- **Finance teams** unable to forecast reliable Monthly Recurring Revenue (MRR)

### What value does this create?

| Without This | With This |
|---|---|
| React *after* customer leaves | Intervene *before* they leave |
| Treat all customers the same | Prioritize high-risk customers |
| Spend retention budget blindly | Target spending for maximum ROI |
| Manual, gut-feel decisions | Data-driven, explainable predictions |

---

## 📁 Project Structure

```
customer-churn-prediction/
│
├── Customer_Churn.csv              # Raw input dataset (Kaggle)
├── Customer_Churn_Cleaned.csv      # Preprocessed dataset
│
├── data_preprocessing.py           # Step 1: Cleaning & feature engineering
├── eda.py                          # Step 2: Exploratory Data Analysis
├── modeling.py                     # Step 3: Model training & evaluation
├── flask_api.py                    # Step 4: REST API for predictions
├── app.py                          # Step 5: Streamlit web app (UI)
│
├── churn_model.pkl                 # Saved Logistic Regression model
├── model_meta.json                 # Feature stats & model metadata
│
├── eda_cleaned_report.png          # EDA visualization report
└── model_building_report.png       # Model evaluation report
```

---

## 📦 Data Collection

**Source:** [Kaggle — Customer Churn Dataset](https://www.kaggle.com)

The dataset contains **~64,374 customer records** with the following raw features:

| Feature | Type | Description |
|---|---|---|
| `CustomerID` | ID | Unique identifier (dropped during preprocessing) |
| `Age` | Numeric | Customer's age |
| `Gender` | Categorical | Male / Female |
| `Tenure` | Numeric | Months with the company |
| `Usage Frequency` | Numeric | Times product used per month |
| `Support Calls` | Numeric | Number of support tickets raised |
| `Payment Delay` | Numeric | Avg. days payment is delayed |
| `Subscription Type` | Categorical | Basic / Premium / Standard |
| `Contract Length` | Ordinal | Monthly / Quarterly / Annual |
| `Total Spend` | Numeric | Total lifetime spend (USD) |
| `Last Interaction` | Numeric | Days since last interaction |
| `Churn` | Target (0/1) | Did the customer churn? |

**Why these features?** Each feature captures a different dimension of customer health — financial behavior (`Payment Delay`, `Total Spend`), product engagement (`Usage Frequency`, `Last Interaction`), and service experience (`Support Calls`).

---

## ⚙️ Data Preprocessing

**Script:** `data_preprocessing.py`

### Step 1 — Load & Inspect
Loaded the CSV, checked shape, data types, and initial statistics.

### Step 2 — Handle Missing Values
- **Numerical columns** → filled with **median** (robust to skew)
- **Categorical columns** → filled with **mode** (most frequent value)

### Step 3 — Remove Noise
- **Duplicate rows** detected and dropped
- **CustomerID** removed (identifier, not a predictive feature)
- **Outlier capping** applied using the IQR method (1.5×IQR) — outliers are *capped* (Winsorized) rather than dropped to preserve data volume
- **Skewness correction** — `log1p` transformation applied to columns with |skew| > 1.0

### Step 4 — Encode Categorical Data

| Column | Strategy | Reason |
|---|---|---|
| `Gender` | Label Encoding (0/1) | Binary — only 2 classes |
| `Contract Length` | Ordinal Encoding (0/1/2) | Has natural order: Monthly < Quarterly < Annual |
| `Subscription Type` | One-Hot Encoding | Nominal — no inherent order |

### Step 5 — Normalize / Scale
Applied **StandardScaler** (Z-score normalization) to all numerical features:
- Centers data to mean = 0, std = 1
- Optimal for Logistic Regression and distance-based models

### Step 6 — Save Cleaned Data
Output saved to `Customer_Churn_Cleaned.csv` — ready for EDA and modeling.

---

## 📊 Exploratory Data Analysis (EDA)

**Script:** `eda.py` | **Output:** `eda_cleaned_report.png`

![EDA Report](eda_cleaned_report.png)

### Key Findings

**Churn Rate Overview**
- Overall churn rate: **~47.4%** — nearly balanced classes, no resampling needed

**Churn by Category**
- **Gender:** Female customers churn at **55%** vs Male at **38.6%** — a significant gap
- **Contract Length:** Monthly contracts churn most (**51.6%**); Annual contracts are most loyal (**46.2%**)
- **Subscription Type:** Churn rates are similar across Basic (48.3%), Standard (47.3%), and Premium (46.5%)

**Key Numerical Signals (Correlation with Churn)**
- `Payment Delay` → **+0.54** — strongest predictor; delayed payments are a major churn signal
- `Support Calls` → **+0.30** — more support tickets = higher dissatisfaction
- `Tenure` → **+0.20** — surprisingly, longer-tenured customers show higher churn (possibly contract cycles)
- `Gender` → **-0.16** — female customers are more likely to churn in this dataset

**Distribution Patterns**
- Churned customers cluster at **higher payment delays** and **more support calls**
- Retained customers show **higher usage frequency** and **total spend**

**Tools Used:** Pandas, Matplotlib, Seaborn

---

## 🤖 Model Building

**Script:** `modeling.py` | **Output:** `model_building_report.png`

![Model Building Report](model_building_report.png)

### Models Trained

Three binary classification models were trained and compared:

| Model | Why Chosen |
|---|---|
| **Logistic Regression** | Fast, interpretable baseline; works well with Z-score scaled features |
| **Random Forest** | Handles non-linear patterns; provides feature importances |
| **Gradient Boosting** | High accuracy; learns from sequential error correction |

**Train/Test Split:** 80/20, stratified to preserve churn ratio

### Model Performance

| Model | Accuracy | Precision | Recall | F1 Score | AUC-ROC | CV-AUC | Status |
|---|---|---|---|---|---|---|---|
| **Logistic Regression** | 0.825 | 0.811 | 0.823 | 0.817 | **0.902** | 0.9038 ±0.0037 | ✅ Good |
| Random Forest | 0.999 | 1.000 | 0.999 | 0.999 | 1.000 | 1.0000 ±0.0000 | ⚠️ Overfit |
| Gradient Boosting | 0.996 | 0.998 | 0.994 | 0.996 | 0.9998 | 0.9999 ±0.0000 | ⚠️ Overfit |

### Model Selection — Why Logistic Regression?

While Random Forest and Gradient Boosting achieve near-perfect scores on the test set, their **CV-AUC = 1.000** signals **overfitting** — they have memorized the training data and will not generalize to real-world customers.

**Logistic Regression** is selected as the production model because:
- **AUC = 0.902** — strong predictive power without overfitting
- **CV-AUC = 0.9038 ± 0.0037** — consistent, stable performance across folds
- **Interpretable coefficients** — each feature's impact on churn can be explained
- **Fast inference** — suitable for real-time API predictions

### Top Predictive Features

**From Random Forest (Feature Importance):**
1. `Payment Delay` — 0.4355 (dominant signal)
2. `Support Calls` — 0.1671
3. `Tenure` — 0.1120
4. `Usage Frequency` — 0.0879
5. `Gender` — 0.0677

**From Logistic Regression (|Coefficients|):**
1. `Payment Delay` — 1.8890 (strongest positive driver of churn)
2. `Support Calls` — 1.0311
3. `Tenure` — 0.5954
4. `Gender` — 0.5688
5. `Usage Frequency` — 0.5224

Both models agree: **Payment Delay and Support Calls are the top churn drivers.**

### Where the Model Works
- Correctly identifies **~82%** of customers who will churn
- Strong at flagging high-risk customers with high payment delays or frequent support tickets
- AUC of 0.902 means it ranks churners above non-churners 90% of the time

### Where the Model Fails
- ~18% of churn cases are missed (false negatives) — customers who leave without strong behavioral signals
- Customers who churn silently (no support calls, no payment delay) are harder to detect
- Model assumes the relationship between features and churn is approximately linear

---

## 🌐 Flask REST API

**Script:** `flask_api.py`

A production-ready REST API exposing the trained model for integration with CRM systems, dashboards, or mobile apps.

**Run the API:**
```bash
python flask_api.py
# → http://localhost:5000
```

### Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Health check + model info |
| `POST` | `/predict` | Single customer prediction |
| `POST` | `/predict/batch` | Batch predictions (up to 10,000) |
| `GET` | `/model/info` | Model metadata & coefficients |

### Example Request

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 35,
    "gender": "Female",
    "tenure": 6,
    "contract": "Monthly",
    "subscription": "Basic",
    "usage_frequency": 4,
    "total_spend": 200,
    "last_interaction": 20,
    "support_calls": 8,
    "payment_delay": 15
  }'
```

### Example Response

```json
{
  "prediction": {
    "will_churn": true,
    "churn_probability": 0.8724,
    "risk_level": "HIGH",
    "confidence": "87.2%"
  },
  "top_5_drivers": [
    { "feature": "Payment Delay", "contribution": 0.92, "direction": "increases_risk" },
    { "feature": "Support Calls", "contribution": 0.74, "direction": "increases_risk" }
  ],
  "recommendation": "Immediate retention action required."
}
```

**Risk Levels:**
- 🔴 `HIGH` — probability ≥ 0.65 → Immediate retention action
- 🟡 `MEDIUM` — probability 0.40–0.64 → Send re-engagement offer
- 🟢 `LOW` — probability < 0.40 → Customer is stable; consider upsell

---

## 🖥️ Web Application

**Script:** `app.py`

An interactive **Streamlit** web application that wraps the prediction API with a user-friendly interface for non-technical teams.

**Run the App:**
```bash
streamlit run app.py
```

Features:
- Input form with sliders and dropdowns for all customer attributes
- Real-time churn probability gauge
- Feature contribution breakdown
- Downloadable batch prediction reports

---

## 🚀 How to Run — End to End

```bash
# 1. Install dependencies
pip install pandas numpy scikit-learn matplotlib seaborn flask streamlit scipy

# 2. Preprocess the data
python data_preprocessing.py

# 3. Run EDA
python eda.py

# 4. Train models and save
python modeling.py

# 5. Start the Flask API
python flask_api.py

# 6. Launch the web app (in a separate terminal)
streamlit run app.py
```

---

## 📚 Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| Data Processing | Pandas, NumPy, SciPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| API | Flask |
| Web App | Streamlit |
| Model Serialization | Pickle |

---

## 📈 Business Impact

By deploying this model, a business could:

- **Identify 82% of churners** before they leave
- **Prioritize outreach** to HIGH-risk customers automatically
- **Reduce churn by 15–25%** with targeted retention offers (industry benchmark)
- **Save thousands in CAC** (Customer Acquisition Cost) per retained customer

---

*Built as a complete ML pipeline — from raw data to production API.*