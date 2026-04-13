"""
============================================================
  Customer Churn Prediction — EDA on Cleaned Data
============================================================
  Use this AFTER preprocessing (Customer_Churn_Cleaned.csv)
  
  Key differences from raw EDA:
  - All numeric columns are Z-score scaled (mean=0, std=1)
  - Gender & Contract Length are label/ordinal encoded
  - Subscription Type is one-hot → Sub_Basic, Sub_Premium, Sub_Standard
  - CustomerID column is removed
============================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')           # Remove this line if running in Jupyter
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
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
# STEP 1 — LOAD CLEANED DATA
# ─────────────────────────────────────────────
print("=" * 55)
print("STEP 1 — LOAD CLEANED DATA")
print("=" * 55)

df = pd.read_csv('Customer_Churn_Cleaned.csv')

# Convert one-hot bool columns to int (if needed)
for col in ['Sub_Basic', 'Sub_Premium', 'Sub_Standard']:
    if col in df.columns:
        df[col] = df[col].astype(int)

print(f"Shape   : {df.shape}")
print(f"Columns : {df.columns.tolist()}")
print(f"\nSample:\n{df.head(3)}")
print(f"\nData Types:\n{df.dtypes}")


# ─────────────────────────────────────────────
# STEP 2 — SUMMARY STATISTICS
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP 2 — SUMMARY STATISTICS")
print("=" * 55)

print(df.describe().round(3))

print(f"\nChurn Distribution:")
print(df['Churn'].value_counts())
print(df['Churn'].value_counts(normalize=True).round(3))


# ─────────────────────────────────────────────
# STEP 3 — PATTERNS: Churn by Encoded Categories
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP 3 — PATTERNS BY CATEGORY")
print("=" * 55)

# Gender: 0 = Female, 1 = Male
print("\nChurn Rate by Gender (0=Female, 1=Male):")
print((df.groupby('Gender')['Churn'].mean() * 100).round(2))

# Contract Length: 0=Monthly, 1=Quarterly, 2=Annual
print("\nChurn Rate by Contract Length (0=Monthly, 1=Quarterly, 2=Annual):")
print((df.groupby('Contract Length')['Churn'].mean() * 100).round(2))

# Subscription Type: one-hot columns
print("\nChurn Rate by Subscription Type:")
for col, label in [('Sub_Basic','Basic'),('Sub_Premium','Premium'),('Sub_Standard','Standard')]:
    if col in df.columns:
        rate = df[df[col] == 1]['Churn'].mean() * 100
        print(f"  {label:<12}: {rate:.2f}%")


# ─────────────────────────────────────────────
# STEP 4 — DISTRIBUTIONS & SKEWNESS
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP 4 — DISTRIBUTIONS (scaled values)")
print("=" * 55)

num_cols = ['Age', 'Tenure', 'Usage Frequency', 'Support Calls',
            'Payment Delay', 'Total Spend', 'Last Interaction']

print("Mean values by Churn (scaled):")
print(df.groupby('Churn')[num_cols].mean().round(3))

print("\nSkewness after scaling:")
for col in num_cols:
    print(f"  {col:<22}: {df[col].skew():.3f}")


# ─────────────────────────────────────────────
# STEP 5 — CORRELATIONS
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP 5 — CORRELATIONS WITH CHURN")
print("=" * 55)

churn_corr = (df.drop('Churn', axis=1)
                .corrwith(df['Churn'])
                .sort_values(ascending=False))
print(churn_corr.round(4))


# ─────────────────────────────────────────────
# STEP 6 — VISUALIZATIONS
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP 6 — GENERATING VISUALIZATIONS")
print("=" * 55)

def style_ax(ax, title=''):
    ax.set_facecolor(PANEL)
    for spine in ax.spines.values():
        spine.set_edgecolor(MUTED); spine.set_linewidth(0.6)
    ax.tick_params(colors=SUBTEXT, labelsize=9)
    ax.xaxis.label.set_color(SUBTEXT)
    ax.yaxis.label.set_color(SUBTEXT)
    if title:
        ax.set_title(title, color=TEXT, fontsize=11,
                     fontweight='bold', pad=10, fontfamily='monospace')

fig = plt.figure(figsize=(24, 32), facecolor=BG)
fig.suptitle('EDA — Customer Churn (Cleaned & Encoded Data)',
             fontsize=24, color=TEXT, fontweight='bold',
             y=0.99, fontfamily='monospace')

gs = gridspec.GridSpec(5, 4, figure=fig, hspace=0.58, wspace=0.38)


# ── ROW 0: Churn Overview ─────────────────────────────

# ① Pie Chart
ax = fig.add_subplot(gs[0, 0])
style_ax(ax, '① Churn Distribution')
counts = df['Churn'].value_counts()
wedges, texts, autos = ax.pie(
    counts, labels=['Retained', 'Churned'],
    colors=[TEAL, CORAL], autopct='%1.1f%%', startangle=140,
    wedgeprops=dict(edgecolor=BG, linewidth=2.5),
    textprops={'color': TEXT, 'fontsize': 10})
for a in autos:
    a.set_color(BG); a.set_fontweight('bold')

# ② Churn by Gender (encoded)
ax = fig.add_subplot(gs[0, 1])
style_ax(ax, '② Churn Rate by Gender')
g_churn = df.groupby('Gender')['Churn'].mean() * 100
bars = ax.bar(['Female (0)', 'Male (1)'], g_churn.values,
              color=[PURPLE, ACCENT], edgecolor=BG, linewidth=1.5, width=0.5)
ax.set_ylabel('Churn Rate (%)')
for b, v in zip(bars, g_churn.values):
    ax.text(b.get_x() + b.get_width()/2, v + 0.5, f'{v:.1f}%',
            ha='center', color=TEXT, fontsize=11, fontweight='bold')
ax.set_ylim(0, 70)

# ③ Churn by Contract Length (ordinal encoded)
ax = fig.add_subplot(gs[0, 2])
style_ax(ax, '③ Churn Rate by Contract')
c_churn = df.groupby('Contract Length')['Churn'].mean() * 100
bars = ax.bar(['Monthly(0)', 'Quarterly(1)', 'Annual(2)'], c_churn.values,
              color=[CORAL, GOLD, TEAL], edgecolor=BG, linewidth=1.5, width=0.5)
ax.set_ylabel('Churn Rate (%)')
for b, v in zip(bars, c_churn.values):
    ax.text(b.get_x() + b.get_width()/2, v + 0.3, f'{v:.1f}%',
            ha='center', color=TEXT, fontsize=11, fontweight='bold')
ax.set_ylim(0, 65)

# ④ Churn by Subscription (one-hot decoded)
ax = fig.add_subplot(gs[0, 3])
style_ax(ax, '④ Churn Rate by Subscription')
sub_labels  = ['Basic', 'Premium', 'Standard']
sub_oh_cols = ['Sub_Basic', 'Sub_Premium', 'Sub_Standard']
sub_churn   = [df[df[c] == 1]['Churn'].mean() * 100 for c in sub_oh_cols]
bars = ax.bar(sub_labels, sub_churn,
              color=[ACCENT, PURPLE, TEAL], edgecolor=BG, linewidth=1.5, width=0.5)
ax.set_ylabel('Churn Rate (%)')
for b, v in zip(bars, sub_churn):
    ax.text(b.get_x() + b.get_width()/2, v + 0.3, f'{v:.1f}%',
            ha='center', color=TEXT, fontsize=11, fontweight='bold')
ax.set_ylim(0, 60)


# ── ROW 1: Distributions (Histograms, scaled) ─────────

dist_pairs = [('Age', '⑤'), ('Tenure', '⑥'),
              ('Support Calls', '⑦'), ('Payment Delay', '⑧')]
for i, (col, num) in enumerate(dist_pairs):
    ax = fig.add_subplot(gs[1, i])
    style_ax(ax, f'{num} {col} Distribution\n(Z-score scaled)')
    ax.hist(df[df['Churn']==0][col], bins=30, alpha=0.75,
            color=TEAL, label='Retained', density=True, edgecolor=BG)
    ax.hist(df[df['Churn']==1][col], bins=30, alpha=0.75,
            color=CORAL, label='Churned', density=True, edgecolor=BG)
    ax.set_xlabel(f'{col} (scaled)')
    ax.set_ylabel('Density')
    ax.legend(facecolor=CARD, labelcolor=TEXT, fontsize=8, edgecolor=MUTED)


# ── ROW 2: Box Plots ──────────────────────────────────

box_cols = ['Usage Frequency', 'Total Spend', 'Last Interaction', 'Tenure']
box_nums = ['⑨', '⑩', '⑪', '⑫']
for i, (col, num) in enumerate(zip(box_cols, box_nums)):
    ax = fig.add_subplot(gs[2, i])
    style_ax(ax, f'{num} {col} by Churn')
    bp = ax.boxplot(
        [df[df['Churn']==0][col], df[df['Churn']==1][col]],
        labels=['Retained', 'Churned'],
        patch_artist=True,
        medianprops=dict(color=GOLD, linewidth=2),
        whiskerprops=dict(color=SUBTEXT),
        capprops=dict(color=SUBTEXT),
        flierprops=dict(marker='o', color=MUTED, alpha=0.3, markersize=2))
    bp['boxes'][0].set_facecolor(TEAL + '55')
    bp['boxes'][0].set_edgecolor(TEAL)
    bp['boxes'][1].set_facecolor(CORAL + '55')
    bp['boxes'][1].set_edgecolor(CORAL)
    ax.set_ylabel(f'{col} (scaled)')


# ── ROW 3: Correlation Heatmap ────────────────────────

ax_heat = fig.add_subplot(gs[3, :3])
style_ax(ax_heat, '⑬ Correlation Heatmap (All Encoded Features)')
corr = df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
cmap = sns.diverging_palette(240, 10, as_cmap=True)
sns.heatmap(corr, mask=mask, cmap=cmap, center=0,
            annot=True, fmt='.2f',
            annot_kws={'size': 7, 'color': TEXT},
            linewidths=0.4, linecolor=BG, ax=ax_heat,
            cbar_kws={'shrink': 0.7})
ax_heat.tick_params(colors=TEXT, labelsize=8)
ax_heat.set_xticklabels(ax_heat.get_xticklabels(), rotation=40, ha='right')
ax_heat.set_yticklabels(ax_heat.get_yticklabels(), rotation=0)

# ⑭ Correlation bar with Churn
ax_corr = fig.add_subplot(gs[3, 3])
style_ax(ax_corr, '⑭ Correlation with Churn')
colors_corr = [TEAL if v < 0 else CORAL for v in churn_corr.values]
ax_corr.barh(churn_corr.index, churn_corr.values,
             color=colors_corr, edgecolor=BG, linewidth=1)
ax_corr.axvline(0, color=MUTED, linewidth=0.8)
ax_corr.set_xlabel('Pearson r')
for i, (idx, val) in enumerate(churn_corr.items()):
    ax_corr.text(val + (0.005 if val >= 0 else -0.005), i,
                 f'{val:.2f}', va='center',
                 ha='left' if val >= 0 else 'right',
                 color=TEXT, fontsize=8)


# ── ROW 4: Scatter, KDE, Mean Comparison ─────────────

# ⑮ Payment Delay vs Support Calls
ax = fig.add_subplot(gs[4, 0])
style_ax(ax, '⑮ Payment Delay vs Support Calls')
ax.scatter(df[df['Churn']==0]['Payment Delay'],
           df[df['Churn']==0]['Support Calls'],
           c=TEAL, alpha=0.15, s=6, label='Retained')
ax.scatter(df[df['Churn']==1]['Payment Delay'],
           df[df['Churn']==1]['Support Calls'],
           c=CORAL, alpha=0.15, s=6, label='Churned')
ax.set_xlabel('Payment Delay (scaled)')
ax.set_ylabel('Support Calls (scaled)')
ax.legend(facecolor=CARD, labelcolor=TEXT, fontsize=8,
          edgecolor=MUTED, markerscale=3)

# ⑯ Tenure vs Total Spend
ax = fig.add_subplot(gs[4, 1])
style_ax(ax, '⑯ Tenure vs Total Spend')
ax.scatter(df[df['Churn']==0]['Tenure'], df[df['Churn']==0]['Total Spend'],
           c=TEAL, alpha=0.15, s=6, label='Retained')
ax.scatter(df[df['Churn']==1]['Tenure'], df[df['Churn']==1]['Total Spend'],
           c=CORAL, alpha=0.15, s=6, label='Churned')
ax.set_xlabel('Tenure (scaled)')
ax.set_ylabel('Total Spend (scaled)')
ax.legend(facecolor=CARD, labelcolor=TEXT, fontsize=8,
          edgecolor=MUTED, markerscale=3)

# ⑰ Support Calls KDE
ax = fig.add_subplot(gs[4, 2])
style_ax(ax, '⑰ Support Calls KDE')
sns.kdeplot(df[df['Churn']==0]['Support Calls'], ax=ax,
            color=TEAL, fill=True, alpha=0.4, label='Retained', linewidth=2)
sns.kdeplot(df[df['Churn']==1]['Support Calls'], ax=ax,
            color=CORAL, fill=True, alpha=0.4, label='Churned', linewidth=2)
ax.set_xlabel('Support Calls (scaled)')
ax.legend(facecolor=CARD, labelcolor=TEXT, fontsize=8, edgecolor=MUTED)

# ⑱ Mean Feature Values — Retained vs Churned
ax = fig.add_subplot(gs[4, 3])
style_ax(ax, '⑱ Mean Feature Values (scaled)')
means = df.groupby('Churn')[num_cols].mean()
x = np.arange(len(num_cols))
w = 0.35
ax.bar(x - w/2, means.loc[0], w, color=TEAL,
       edgecolor=BG, linewidth=1, label='Retained')
ax.bar(x + w/2, means.loc[1], w, color=CORAL,
       edgecolor=BG, linewidth=1, label='Churned')
ax.set_xticks(x)
ax.set_xticklabels([c.replace(' ', '\n') for c in num_cols],
                   fontsize=7, color=SUBTEXT)
ax.legend(facecolor=CARD, labelcolor=TEXT, fontsize=8, edgecolor=MUTED)
ax.set_ylabel('Mean (scaled)')
ax.axhline(0, color=MUTED, linewidth=0.8, linestyle='--')


# ── Save ──────────────────────────────────────────────
fig.patch.set_facecolor(BG)
plt.savefig('eda_cleaned_report.png', dpi=150, bbox_inches='tight',
            facecolor=BG, edgecolor='none')

print("✅ Saved → eda_cleaned_report.png")
print("=" * 55)
print("EDA COMPLETE")
print("=" * 55)