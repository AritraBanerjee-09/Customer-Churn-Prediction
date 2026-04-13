"""
============================================================
  Customer Churn Prediction — Data Preprocessing Pipeline
============================================================
Steps:
  1. Load & Inspect
  2. Handle Missing Values
  3. Remove Noise (Duplicates + Outliers)
  4. Encode Categorical Data
  5. Normalize / Scale
  6. Save Cleaned Data
============================================================
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# STEP 1 — LOAD & INSPECT
# ─────────────────────────────────────────────
print("=" * 55)
print("STEP 1 — LOAD & INSPECT")
print("=" * 55)

df = pd.read_csv('Customer_Churn.csv')

print(f"Shape       : {df.shape}")
print(f"Columns     : {list(df.columns)}")
print(f"\nData Types:\n{df.dtypes}")
print(f"\nFirst 3 Rows:\n{df.head(3)}")


# ─────────────────────────────────────────────
# STEP 2 — HANDLE MISSING VALUES
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP 2 — HANDLE MISSING VALUES")
print("=" * 55)

missing = df.isnull().sum()
missing_pct = (missing / len(df)) * 100
missing_report = pd.DataFrame({'Missing Count': missing,
                               'Missing %': missing_pct})
print(missing_report[missing_report['Missing Count'] > 0]
      .to_string() or "✅ No missing values found.")

# Strategy (applied defensively even if clean):
#   Numerical  → fill with MEDIAN  (robust to skew)
#   Categorical → fill with MODE   (most frequent)

num_cols = df.select_dtypes(include=np.number).columns.tolist()
cat_cols = df.select_dtypes(include='object').columns.tolist()

for col in num_cols:
    if df[col].isnull().any():
        df[col].fillna(df[col].median(), inplace=True)
        print(f"  Filled '{col}' (numeric) with median = {df[col].median():.2f}")

for col in cat_cols:
    if df[col].isnull().any():
        df[col].fillna(df[col].mode()[0], inplace=True)
        print(f"  Filled '{col}' (categorical) with mode = {df[col].mode()[0]}")

print(f"Missing after treatment: {df.isnull().sum().sum()}")


# ─────────────────────────────────────────────
# STEP 3 — REMOVE NOISE
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP 3 — REMOVE NOISE")
print("=" * 55)

# 3a. Remove Duplicate Rows
before = len(df)
df.drop_duplicates(inplace=True)
print(f"Duplicates removed : {before - len(df)} rows")

# 3b. Drop CustomerID (not a feature)
df.drop(columns=['CustomerID'], inplace=True)
print("Dropped 'CustomerID' (identifier, not a feature)")

# 3c. Outlier Detection & Capping using IQR
#     We CAP (Winsorize) instead of DROP to preserve data volume.
feature_cols = [c for c in df.select_dtypes(include=np.number).columns
                if c != 'Churn']

print("\nOutlier Capping (IQR method — 1.5×IQR):")
for col in feature_cols:
    Q1  = df[col].quantile(0.25)
    Q3  = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    n_out = df[(df[col] < lower) | (df[col] > upper)].shape[0]
    df[col] = df[col].clip(lower=lower, upper=upper)
    print(f"  {col:<20} outliers={n_out}  "
          f"bounds=[{lower:.1f}, {upper:.1f}]")

# 3d. Skewness check (log-transform if |skew| > 1)
print("\nSkewness Check (log1p applied if |skew| > 1.0):")
for col in feature_cols:
    skew = df[col].skew()
    if abs(skew) > 1.0:
        df[col] = np.log1p(df[col])
        print(f"  {col:<20} skew={skew:.3f}  → log1p applied")
    else:
        print(f"  {col:<20} skew={skew:.3f}  → OK, no transform needed")


# ─────────────────────────────────────────────
# STEP 4 — ENCODE CATEGORICAL DATA
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP 4 — ENCODE CATEGORICAL DATA")
print("=" * 55)

# Strategy:
#   Binary (2 classes)    → Label Encoding
#   Nominal (>2, no order) → One-Hot Encoding
#   Ordinal (ordered)     → Manual Ordinal Map

# 4a. Gender — Binary → Label Encode
le = LabelEncoder()
df['Gender'] = le.fit_transform(df['Gender'])
print(f"Label Encoded  'Gender'           : {dict(zip(le.classes_, le.transform(le.classes_)))}")

# 4b. Contract Length — Ordinal → Manual Map
contract_order = {'Monthly': 0, 'Quarterly': 1, 'Annual': 2}
df['Contract Length'] = df['Contract Length'].map(contract_order)
print(f"Ordinal Encoded 'Contract Length' : {contract_order}")

# 4c. Subscription Type — Nominal → One-Hot Encode
df = pd.get_dummies(df, columns=['Subscription Type'], prefix='Sub', drop_first=False)
sub_cols = [c for c in df.columns if c.startswith('Sub_')]
print(f"One-Hot Encoded 'Subscription Type': {sub_cols}")

print(f"\nShape after encoding: {df.shape}")
print(f"Columns: {list(df.columns)}")


# ─────────────────────────────────────────────
# STEP 5 — NORMALIZE / SCALE
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP 5 — NORMALIZE / SCALE")
print("=" * 55)

# Strategy:
#   StandardScaler  → Z-score normalization (mean=0, std=1)
#                      Best for Logistic Regression, SVM
#   MinMaxScaler    → Scale to [0, 1]
#                      Best for Neural Networks, KNN
#
# We use StandardScaler here (recommended for this dataset).

X = df.drop('Churn', axis=1)
y = df['Churn']

cols_to_scale = X.select_dtypes(include=np.number).columns.tolist()

scaler = StandardScaler()
X[cols_to_scale] = scaler.fit_transform(X[cols_to_scale])

print(f"StandardScaler applied to {len(cols_to_scale)} columns:")
for col in cols_to_scale:
    print(f"  {col:<25} mean={X[col].mean():.4f}  std={X[col].std():.4f}")


# ─────────────────────────────────────────────
# STEP 6 — SAVE CLEANED DATA
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP 6 — SAVE CLEANED DATA")
print("=" * 55)

df_final = pd.concat([X, y.reset_index(drop=True)], axis=1)
df_final.to_csv('Customer_Churn_Cleaned.csv', index=False)

print(f"✅ Saved → Customer_Churn_Cleaned.csv")
print(f"   Final shape : {df_final.shape}")
print(f"   Churn dist  : {y.value_counts().to_dict()}")
print("\n" + "=" * 55)
print("PREPROCESSING COMPLETE")
print("=" * 55)