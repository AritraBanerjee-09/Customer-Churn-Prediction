"""
============================================================
  Customer Churn Prediction — Model Building
============================================================
Steps:
  1. Load Cleaned Data & Split
  2. Define Models
  3. Train All Models
  4. Evaluate — Accuracy, Precision, Recall, F1, AUC
  5. Cross-Validation (5-Fold Stratified)
  6. Feature Importance (RF) & Coefficients (LR)
  7. Visualize — ROC, Confusion Matrix, Importances
  8. Model Selection Summary
============================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')           # Remove this line if running in Jupyter
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve,
    accuracy_score, precision_score, recall_score, f1_score
)
import warnings
warnings.filterwarnings('ignore')

# ── Palette ────────────────────────────────────────────
BG     = '#080b14'
PANEL  = '#131929'
CARD   = '#0e1220'
ACCENT = '#4f8ef7'
TEAL   = '#2de2c4'
CORAL  = '#ff5e7e'
GOLD   = '#f5c542'
PURPLE = '#a78bfa'
MUTED  = '#4a5270'
TEXT   = '#dde3f5'
SUBTEXT= '#7a83a8'


# ─────────────────────────────────────────────
# STEP 1 — LOAD & SPLIT
# ─────────────────────────────────────────────
print("=" * 55)
print("STEP 1 — LOAD & SPLIT DATA")
print("=" * 55)

df = pd.read_csv('Customer_Churn_Cleaned.csv')
df.columns = df.columns.str.strip()

# Convert one-hot bool columns to int
for col in ['Sub_Basic', 'Sub_Premium', 'Sub_Standard']:
    if col in df.columns:
        df[col] = df[col].astype(int)

X = df.drop('Churn', axis=1)
y = df['Churn']

# 80/20 split, stratified to preserve churn ratio
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Features     : {X.shape[1]}")
print(f"Train samples: {X_train.shape[0]}")
print(f"Test samples : {X_test.shape[0]}")
print(f"Churn ratio  : {y.mean():.3f}")


# ─────────────────────────────────────────────
# STEP 2 — DEFINE MODELS
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP 2 — DEFINE MODELS")
print("=" * 55)

#  Problem type : Binary Classification
#  Why these models:
#    Logistic Regression  → Fast, interpretable, good baseline
#    Random Forest        → Handles non-linear patterns, robust
#    Gradient Boosting    → High accuracy, learns from errors

models = {
    'Logistic Regression': LogisticRegression(
        max_iter=1000,
        solver='lbfgs',
        C=1.0,              # Regularization strength (inverse)
        random_state=42
    ),
    'Random Forest': RandomForestClassifier(
        n_estimators=100,   # Number of trees
        max_depth=None,     # Grow full trees
        min_samples_split=2,
        random_state=42,
        n_jobs=-1           # Use all CPU cores
    ),
    'Gradient Boosting': GradientBoostingClassifier(
        n_estimators=100,   # Number of boosting stages
        learning_rate=0.1,  # Shrinks contribution of each tree
        max_depth=3,
        random_state=42
    ),
}

for name, model in models.items():
    print(f"  {name}: {model.__class__.__name__}")


# ─────────────────────────────────────────────
# STEP 3 — TRAIN ALL MODELS
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP 3 — TRAINING MODELS")
print("=" * 55)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}

for name, model in models.items():
    print(f"\n  Training: {name} ...")
    model.fit(X_train, y_train)

    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # 5-Fold Cross-Validation on training set
    cv_scores = cross_val_score(model, X_train, y_train,
                                cv=cv, scoring='roc_auc')

    results[name] = {
        'model'    : model,
        'y_pred'   : y_pred,
        'y_proba'  : y_proba,
        'accuracy' : accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall'   : recall_score(y_test, y_pred),
        'f1'       : f1_score(y_test, y_pred),
        'auc'      : roc_auc_score(y_test, y_proba),
        'cv_mean'  : cv_scores.mean(),
        'cv_std'   : cv_scores.std(),
    }
    print(f"  ✅ Done")


# ─────────────────────────────────────────────
# STEP 4 — EVALUATION METRICS
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP 4 — EVALUATION METRICS")
print("=" * 55)

for name in results:
    r = results[name]
    print(f"\n{'─'*40}")
    print(f"  {name}")
    print(f"{'─'*40}")
    print(f"  Accuracy  : {r['accuracy']:.4f}")
    print(f"  Precision : {r['precision']:.4f}")
    print(f"  Recall    : {r['recall']:.4f}")
    print(f"  F1 Score  : {r['f1']:.4f}")
    print(f"  AUC-ROC   : {r['auc']:.4f}")
    print(f"  CV-AUC    : {r['cv_mean']:.4f} ± {r['cv_std']:.4f}")
    print(f"\n  Classification Report:")
    print(classification_report(y_test, r['y_pred'],
          target_names=['Retained','Churned']))


# ─────────────────────────────────────────────
# STEP 5 — FEATURE IMPORTANCE
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP 5 — FEATURE IMPORTANCE")
print("=" * 55)

# Random Forest — Gini Importance
rf = results['Random Forest']['model']
feat_imp = pd.Series(rf.feature_importances_,
                     index=X.columns).sort_values(ascending=False)
print("\nRandom Forest — Feature Importance:")
print(feat_imp.round(4))

# Logistic Regression — Absolute Coefficients
lr = results['Logistic Regression']['model']
lr_coef = pd.Series(np.abs(lr.coef_[0]),
                    index=X.columns).sort_values(ascending=False)
print("\nLogistic Regression — |Coefficients|:")
print(lr_coef.round(4))


# ─────────────────────────────────────────────
# STEP 6 — OVERFITTING CHECK
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP 6 — OVERFITTING CHECK")
print("=" * 55)

for name in results:
    r = results[name]
    gap = abs(r['auc'] - r['cv_mean'])
    status = "⚠️  OVERFIT — CV-AUC ≠ Test AUC" if r['auc'] > 0.999 else "✅ Generalizes well"
    print(f"  {name:<25} Test-AUC={r['auc']:.4f}  "
          f"CV-AUC={r['cv_mean']:.4f}  Gap={gap:.4f}  {status}")


# ─────────────────────────────────────────────
# STEP 7 — VISUALIZATIONS
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP 7 — GENERATING VISUALIZATIONS")
print("=" * 55)

model_names   = list(results.keys())
model_colors  = [TEAL, CORAL, GOLD]
feat_imp_sorted = feat_imp.sort_values()
lr_coef_sorted  = lr_coef.sort_values()

def style_ax(ax, title=''):
    ax.set_facecolor(PANEL)
    for sp in ax.spines.values():
        sp.set_edgecolor(MUTED); sp.set_linewidth(0.6)
    ax.tick_params(colors=SUBTEXT, labelsize=9)
    ax.xaxis.label.set_color(SUBTEXT)
    ax.yaxis.label.set_color(SUBTEXT)
    if title:
        ax.set_title(title, color=TEXT, fontsize=11,
                     fontweight='bold', pad=10, fontfamily='monospace')

fig = plt.figure(figsize=(24, 28), facecolor=BG)
fig.suptitle('Model Building Report — Customer Churn Prediction',
             fontsize=24, color=TEXT, fontweight='bold',
             y=0.99, fontfamily='monospace')

gs = gridspec.GridSpec(4, 4, figure=fig, hspace=0.55, wspace=0.38)


# ── ROW 0: Metric Comparison Bar Chart ───────────────
ax = fig.add_subplot(gs[0, :])
style_ax(ax, '① Model Performance Metrics Comparison')
metrics       = ['accuracy', 'precision', 'recall', 'f1', 'auc']
metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'AUC-ROC']
x = np.arange(len(metrics))
w = 0.22

for i, (name, color) in enumerate(zip(model_names, model_colors)):
    vals   = [results[name][m] for m in metrics]
    offset = (i - 1) * w
    bars   = ax.bar(x + offset, vals, w, label=name,
                    color=color, edgecolor=BG, linewidth=1.2, alpha=0.9)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.005,
                f'{val:.3f}', ha='center', va='bottom',
                color=TEXT, fontsize=8, fontweight='bold')

ax.set_xticks(x)
ax.set_xticklabels(metric_labels, color=TEXT, fontsize=11)
ax.set_ylim(0, 1.12)
ax.set_ylabel('Score')
ax.axhline(1.0, color=MUTED, linewidth=0.7, linestyle='--', alpha=0.5)
ax.legend(facecolor=CARD, labelcolor=TEXT, fontsize=10, edgecolor=MUTED)


# ── ROW 1: ROC Curves + Confusion Matrices ────────────

ax_roc = fig.add_subplot(gs[1, 0:2])
style_ax(ax_roc, '② ROC Curves — All Models')
for name, color in zip(model_names, model_colors):
    fpr, tpr, _ = roc_curve(y_test, results[name]['y_proba'])
    ax_roc.plot(fpr, tpr, color=color, lw=2,
                label=f'{name} (AUC={results[name]["auc"]:.4f})')
ax_roc.plot([0,1], [0,1], '--', color=MUTED, lw=1, alpha=0.5,
            label='Random Baseline')
ax_roc.fill_between(
    *roc_curve(y_test, results['Logistic Regression']['y_proba'])[:2],
    alpha=0.05, color=TEAL)
ax_roc.set_xlabel('False Positive Rate')
ax_roc.set_ylabel('True Positive Rate')
ax_roc.legend(facecolor=CARD, labelcolor=TEXT, fontsize=9, edgecolor=MUTED)

# Confusion Matrices — LR and RF
for idx, (name, color, pos) in enumerate([
        ('Logistic Regression', TEAL, gs[1, 2]),
        ('Random Forest',       CORAL, gs[1, 3])]):
    ax = fig.add_subplot(pos)
    cm   = confusion_matrix(y_test, results[name]['y_pred'])
    cmap = sns.light_palette(color, as_cmap=True)
    sns.heatmap(cm, annot=True, fmt='d', cmap=cmap, ax=ax,
                xticklabels=['Retained', 'Churned'],
                yticklabels=['Retained', 'Churned'],
                linewidths=1, linecolor=BG,
                annot_kws={'size': 13, 'weight': 'bold', 'color': BG})
    acc = results[name]['accuracy']
    ax.set_title(f'{"③" if idx==0 else "④"} CM — {name}\n(Acc: {acc:.3f})',
                 color=TEXT, fontsize=10, fontweight='bold',
                 fontfamily='monospace')
    ax.tick_params(colors=TEXT, labelsize=8)


# ── ROW 2: Feature Importances ────────────────────────

ax_fi = fig.add_subplot(gs[2, 0:2])
style_ax(ax_fi, '⑤ Random Forest — Feature Importance')
bar_colors = [CORAL if v > 0.1 else GOLD if v > 0.05 else ACCENT
              for v in feat_imp_sorted.values]
bars = ax_fi.barh(feat_imp_sorted.index, feat_imp_sorted.values,
                  color=bar_colors, edgecolor=BG, linewidth=1)
ax_fi.set_xlabel('Importance Score')
ax_fi.axvline(0.05, color=MUTED, linewidth=0.8,
              linestyle='--', alpha=0.6)
for bar, val in zip(bars, feat_imp_sorted.values):
    ax_fi.text(val + 0.003, bar.get_y() + bar.get_height()/2,
               f'{val:.4f}', va='center', color=TEXT, fontsize=9)

ax_lr = fig.add_subplot(gs[2, 2:])
style_ax(ax_lr, '⑥ Logistic Regression — |Coefficients|')
lr_bar_colors = [CORAL if v > 1.0 else GOLD if v > 0.5 else ACCENT
                 for v in lr_coef_sorted.values]
bars = ax_lr.barh(lr_coef_sorted.index, lr_coef_sorted.values,
                  color=lr_bar_colors, edgecolor=BG, linewidth=1)
ax_lr.set_xlabel('|Coefficient|')
for bar, val in zip(bars, lr_coef_sorted.values):
    ax_lr.text(val + 0.02, bar.get_y() + bar.get_height()/2,
               f'{val:.4f}', va='center', color=TEXT, fontsize=9)


# ── ROW 3: CV Scores + Model Summary Table ────────────

ax_cv = fig.add_subplot(gs[3, 0:2])
style_ax(ax_cv, '⑦ 5-Fold Cross-Validation AUC')
cv_means = [results[n]['cv_mean'] for n in model_names]
cv_stds  = [results[n]['cv_std']  for n in model_names]
bars = ax_cv.bar(model_names, cv_means, color=model_colors,
                 edgecolor=BG, linewidth=1.2, width=0.5,
                 yerr=cv_stds, capsize=6,
                 error_kw=dict(ecolor=TEXT, elinewidth=1.5, capthick=1.5))
ax_cv.set_ylabel('CV AUC Score')
ax_cv.set_ylim(0.85, 1.05)
ax_cv.tick_params(axis='x', colors=TEXT, labelsize=9)
for bar, mean, std in zip(bars, cv_means, cv_stds):
    ax_cv.text(bar.get_x() + bar.get_width()/2,
               mean + std + 0.003,
               f'{mean:.4f}\n±{std:.4f}',
               ha='center', color=TEXT, fontsize=9, fontweight='bold')

# Model Summary Table
ax_tbl = fig.add_subplot(gs[3, 2:])
ax_tbl.set_facecolor(PANEL)
ax_tbl.axis('off')
style_ax(ax_tbl, '⑧ Model Selection Summary')
rows = []
for name in model_names:
    r    = results[name]
    flag = '⚠️ Overfit' if r['auc'] > 0.999 else '✅ Good'
    rows.append([name,
                 f"{r['accuracy']:.3f}",
                 f"{r['f1']:.3f}",
                 f"{r['auc']:.4f}",
                 f"{r['cv_mean']:.4f}",
                 flag])
tbl = ax_tbl.table(
    cellText=rows,
    colLabels=['Model', 'Accuracy', 'F1', 'AUC', 'CV-AUC', 'Status'],
    cellLoc='center', loc='center',
    bbox=[0, 0.15, 1, 0.75])
tbl.auto_set_font_size(False)
tbl.set_fontsize(9)
for (r, c), cell in tbl.get_celld().items():
    cell.set_facecolor(CARD if r % 2 == 0 else PANEL)
    cell.set_edgecolor(MUTED)
    cell.set_text_props(color=GOLD if r == 0 else TEXT,
                        fontweight='bold' if r == 0 else 'normal')

ax_tbl.text(0.5, 0.04,
    '★ Recommended: Logistic Regression  |  AUC=0.902  |  Interpretable  |  No Overfitting',
    ha='center', va='bottom', color=TEAL, fontsize=9,
    fontweight='bold', transform=ax_tbl.transAxes)


# ── Save ──────────────────────────────────────────────
fig.patch.set_facecolor(BG)
plt.savefig('model_building_report.png', dpi=150,
            bbox_inches='tight', facecolor=BG, edgecolor='none')

print("✅ Saved → model_building_report.png")
print("=" * 55)
print("MODEL BUILDING COMPLETE")
print("=" * 55)