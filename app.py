"""
============================================================
  Customer Churn Prediction — Streamlit Deployment App
============================================================
  Run with:  streamlit run app.py
  Requires:  churn_model.pkl  in same directory
============================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── PAGE CONFIG ────────────────────────────────────────
st.set_page_config(
    page_title="Churn Predictor",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── DARK THEME CSS ──────────────────────────────────────
st.markdown("""
<style>
  /* Global */
  html, body, [class*="css"] {
    font-family: 'DM Sans', 'Segoe UI', sans-serif;
    background-color: #080b14;
    color: #dde3f5;
  }
  .stApp { background-color: #080b14; }

  /* Sidebar */
  section[data-testid="stSidebar"] {
    background-color: #0e1220;
    border-right: 1px solid #1e2d45;
  }
  section[data-testid="stSidebar"] .stMarkdown h2 {
    color: #2de2c4;
    font-size: 13px;
    letter-spacing: 0.1em;
    text-transform: uppercase;
  }

  /* Sliders & inputs */
  .stSlider > div > div > div > div { background-color: #4f8ef7 !important; }
  .stSelectbox > div > div { background-color: #111827 !important; border: 1px solid #1e2d45 !important; }
  div[data-baseweb="input"] { background-color: #111827 !important; border: 1px solid #1e2d45 !important; }

  /* Metric cards */
  div[data-testid="metric-container"] {
    background: #111827;
    border: 1px solid #1e2d45;
    border-radius: 12px;
    padding: 16px 20px;
  }
  div[data-testid="metric-container"] label { color: #7a83a8 !important; font-size: 11px; letter-spacing: 0.08em; }
  div[data-testid="metric-container"] div[data-testid="stMetricValue"] { color: #dde3f5 !important; font-size: 28px; font-weight: 700; }

  /* Buttons */
  .stButton > button {
    background: linear-gradient(135deg, #4f8ef7, #2de2c4);
    color: #080b14;
    font-weight: 700;
    border: none;
    border-radius: 10px;
    padding: 12px 32px;
    font-size: 15px;
    letter-spacing: 0.03em;
    transition: opacity 0.2s;
    width: 100%;
  }
  .stButton > button:hover { opacity: 0.85; }

  /* Tabs */
  .stTabs [data-baseweb="tab-list"] { background-color: #0e1220; border-radius: 8px; gap: 4px; }
  .stTabs [data-baseweb="tab"] { background-color: transparent; color: #7a83a8; border-radius: 6px; padding: 8px 20px; }
  .stTabs [aria-selected="true"] { background-color: #111827 !important; color: #dde3f5 !important; }

  /* Divider */
  hr { border-color: #1e2d45; }

  /* Headers */
  h1, h2, h3 { color: #dde3f5 !important; }
  h1 { font-size: 26px !important; }

  /* Alert boxes */
  .risk-high {
    background: rgba(255,94,126,0.12);
    border: 1px solid rgba(255,94,126,0.4);
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
  }
  .risk-low {
    background: rgba(45,226,196,0.1);
    border: 1px solid rgba(45,226,196,0.3);
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
  }
  .risk-medium {
    background: rgba(245,197,66,0.1);
    border: 1px solid rgba(245,197,66,0.3);
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
  }
  .feature-pill {
    display: inline-block;
    background: rgba(79,142,247,0.12);
    border: 1px solid rgba(79,142,247,0.25);
    border-radius: 20px;
    padding: 4px 14px;
    font-size: 12px;
    color: #4f8ef7;
    margin: 3px;
  }
</style>
""", unsafe_allow_html=True)


# ── LOAD MODEL ─────────────────────────────────────────
@st.cache_resource
def load_model():
    base = os.path.dirname(__file__)
    with open(os.path.join(base, 'churn_model.pkl'), 'rb') as f:
        model = pickle.load(f)
    with open(os.path.join(base, 'model_meta.json')) as f:
        meta = json.load(f)
    return model, meta

model, meta = load_model()
FEATURES = meta['features']


# ── HELPERS ────────────────────────────────────────────
BG    = '#080b14'
PANEL = '#111827'
CARD  = '#0e1220'
TEAL  = '#2de2c4'
CORAL = '#ff5e7e'
GOLD  = '#f5c542'
MUTED = '#3a4a6b'
TEXT  = '#dde3f5'
SUB   = '#7a83a8'

def risk_color(p):
    if p >= 0.65: return CORAL
    if p >= 0.40: return GOLD
    return TEAL

def risk_label(p):
    if p >= 0.65: return "HIGH RISK", "🔴"
    if p >= 0.40: return "MEDIUM RISK", "🟡"
    return "LOW RISK", "🟢"

def make_gauge(prob):
    fig, ax = plt.subplots(figsize=(5, 2.8), subplot_kw=dict(polar=False))
    fig.patch.set_facecolor(CARD)
    ax.set_facecolor(CARD)
    ax.set_xlim(0, 10); ax.set_ylim(0, 5)
    ax.axis('off')

    # Track (background arc)
    theta = np.linspace(np.pi, 0, 200)
    r = 3.5
    cx, cy = 5, 0.8
    ax.plot(cx + r*np.cos(theta), cy + r*np.sin(theta),
            color=MUTED, linewidth=18, solid_capstyle='round', alpha=0.4)

    # Colored fill arc
    fill = np.linspace(np.pi, np.pi - np.pi*prob, 200)
    color = risk_color(prob)
    ax.plot(cx + r*np.cos(fill), cy + r*np.sin(fill),
            color=color, linewidth=18, solid_capstyle='round', alpha=0.9)

    # Needle
    angle = np.pi - np.pi * prob
    nx = cx + 2.8 * np.cos(angle)
    ny = cy + 2.8 * np.sin(angle)
    ax.annotate('', xy=(nx, ny), xytext=(cx, cy),
                arrowprops=dict(arrowstyle='->', color=TEXT,
                                lw=2.5, mutation_scale=18))
    ax.plot(cx, cy, 'o', color=TEXT, ms=7, zorder=5)

    # Labels
    ax.text(cx, cy + 1.3, f'{prob*100:.1f}%',
            ha='center', va='center', color=TEXT,
            fontsize=26, fontweight='bold', fontfamily='monospace')
    ax.text(1.2, 0.3, '0%', color=SUB, fontsize=9, fontfamily='monospace')
    ax.text(8.5, 0.3, '100%', color=SUB, fontsize=9, fontfamily='monospace', ha='right')

    plt.tight_layout(pad=0.1)
    return fig

def make_feature_bar(input_df, model):
    coef = model.coef_[0]
    values = input_df.values[0]
    contributions = coef * values
    series = pd.Series(contributions, index=FEATURES).sort_values()

    fig, ax = plt.subplots(figsize=(7, 4.5))
    fig.patch.set_facecolor(PANEL)
    ax.set_facecolor(PANEL)

    colors = [CORAL if v > 0 else TEAL for v in series.values]
    bars = ax.barh(series.index, series.values, color=colors,
                   edgecolor=CARD, linewidth=0.8, height=0.65)

    ax.axvline(0, color=MUTED, linewidth=1)
    for spine in ax.spines.values():
        spine.set_edgecolor(MUTED); spine.set_linewidth(0.5)
    ax.tick_params(colors=SUB, labelsize=9)
    ax.xaxis.label.set_color(SUB)
    ax.yaxis.label.set_color(SUB)
    ax.set_title('Feature Contribution to Churn Probability',
                 color=TEXT, fontsize=10, pad=10, fontfamily='monospace')
    ax.set_xlabel('Contribution (coef × scaled value)', color=SUB, fontsize=9)

    for bar, val in zip(bars, series.values):
        ax.text(val + (0.02 if val >= 0 else -0.02),
                bar.get_y() + bar.get_height()/2,
                f'{val:+.3f}', va='center',
                ha='left' if val >= 0 else 'right',
                color=TEXT, fontsize=8.5, fontfamily='monospace')

    red_p  = mpatches.Patch(color=CORAL, label='Increases churn risk')
    teal_p = mpatches.Patch(color=TEAL,  label='Decreases churn risk')
    ax.legend(handles=[red_p, teal_p], facecolor=CARD,
              labelcolor=TEXT, fontsize=8, edgecolor=MUTED)
    plt.tight_layout()
    return fig


# ── SIDEBAR — CUSTOMER INPUTS ──────────────────────────
with st.sidebar:
    st.markdown("## 📋 Customer Profile")
    st.markdown("---")

    st.markdown("**Demographics**")
    age    = st.slider("Age", 18, 70, 35)
    gender = st.selectbox("Gender", ["Female", "Male"])

    st.markdown("**Account**")
    tenure         = st.slider("Tenure (months)", 1, 60, 24)
    contract       = st.selectbox("Contract Length", ["Monthly", "Quarterly", "Annual"])
    subscription   = st.selectbox("Subscription Type", ["Basic", "Premium", "Standard"])

    st.markdown("**Behaviour**")
    usage_freq    = st.slider("Usage Frequency (sessions/month)", 1, 30, 12)
    total_spend   = st.slider("Total Spend ($)", 50, 1000, 400)
    last_interact = st.slider("Days Since Last Interaction", 1, 30, 10)

    st.markdown("**Support & Payments**")
    support_calls  = st.slider("Support Calls (last 6mo)", 0, 10, 2)
    payment_delay  = st.slider("Payment Delay (days avg)", 0, 30, 5)

    st.markdown("---")
    predict_btn = st.button("⚡ Predict Churn")


# ── ENCODE INPUT ───────────────────────────────────────
def encode_input():
    gender_enc   = 1 if gender == "Male" else 0
    contract_enc = {"Monthly": 0, "Quarterly": 1, "Annual": 2}[contract]
    sub_basic    = 1 if subscription == "Basic"    else 0
    sub_premium  = 1 if subscription == "Premium"  else 0
    sub_standard = 1 if subscription == "Standard" else 0

    # Apply the same StandardScaler stats used in preprocessing
    # (values from model_meta.json)
    stats = meta['feature_stats']
    def scale(val, col):
        return (val - stats[col]['mean']) / stats[col]['std']

    row = {
        'Age':              scale(age,           'Age'),
        'Gender':           scale(gender_enc,    'Gender'),
        'Tenure':           scale(tenure,        'Tenure'),
        'Usage Frequency':  scale(usage_freq,    'Usage Frequency'),
        'Support Calls':    scale(support_calls, 'Support Calls'),
        'Payment Delay':    scale(payment_delay, 'Payment Delay'),
        'Contract Length':  scale(contract_enc,  'Contract Length'),
        'Total Spend':      scale(total_spend,   'Total Spend'),
        'Last Interaction': scale(last_interact, 'Last Interaction'),
        'Sub_Basic':        scale(sub_basic,     'Sub_Basic'),
        'Sub_Premium':      scale(sub_premium,   'Sub_Premium'),
        'Sub_Standard':     scale(sub_standard,  'Sub_Standard'),
    }
    return pd.DataFrame([row], columns=FEATURES)


# ── HEADER ─────────────────────────────────────────────
col_title, col_meta = st.columns([3, 1])
with col_title:
    st.markdown("""
    <h1 style='margin-bottom:4px'>📉 Customer Churn Predictor</h1>
    <p style='color:#7a83a8;font-size:13px;margin-top:0'>
      Logistic Regression · AUC 0.9023 · 64,375 training samples
    </p>
    """, unsafe_allow_html=True)
with col_meta:
    st.metric("Model AUC", "0.9023")
    st.metric("F1 Score",  "0.817")

st.markdown("---")


# ── TABS ───────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🎯  Single Prediction", "📊  Batch Prediction", "📖  Model Info"])


# ════════════════════════════════════════════════════════
# TAB 1 — SINGLE PREDICTION
# ════════════════════════════════════════════════════════
with tab1:
    if predict_btn or True:   # Always show default state
        input_df = encode_input()
        prob     = float(model.predict_proba(input_df)[0, 1])
        label, icon = risk_label(prob)
        color = risk_color(prob)

        col_gauge, col_result, col_meta2 = st.columns([1.2, 1, 1])

        with col_gauge:
            st.subheader("Churn Probability")
            fig_gauge = make_gauge(prob)
            st.pyplot(fig_gauge, use_container_width=True)
            plt.close()

        with col_result:
            st.subheader("Risk Assessment")
            st.markdown(f"""
            <div class="{'risk-high' if prob>=0.65 else 'risk-low' if prob<0.4 else 'risk-medium'}">
              <div style='font-size:36px'>{icon}</div>
              <div style='font-size:22px;font-weight:700;color:{"#ff5e7e" if prob>=0.65 else "#2de2c4" if prob<0.4 else "#f5c542"};
                          font-family:monospace;margin:8px 0'>{label}</div>
              <div style='color:#7a83a8;font-size:13px'>
                Churn probability: <strong style='color:#dde3f5'>{prob*100:.1f}%</strong>
              </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            if prob >= 0.65:
                st.error("🚨 **Urgent action needed.** High retention cost.")
                st.markdown("**Recommended Actions:**")
                st.markdown("- 📞 Schedule proactive outreach call")
                st.markdown("- 🎁 Offer loyalty discount / upgrade")
                st.markdown("- 🔄 Review open support tickets")
            elif prob >= 0.40:
                st.warning("⚠️ **Monitor closely.** Medium-risk customer.")
                st.markdown("**Recommended Actions:**")
                st.markdown("- 📧 Send re-engagement email")
                st.markdown("- 📊 Check usage drop patterns")
            else:
                st.success("✅ **Healthy customer.** Likely to stay.")
                st.markdown("**Recommended Actions:**")
                st.markdown("- 🌟 Upsell opportunity — stable user")
                st.markdown("- 📝 Collect NPS survey")

        with col_meta2:
            st.subheader("Input Summary")
            st.markdown(f"""
            <div style='background:#111827;border:1px solid #1e2d45;border-radius:10px;padding:16px;font-size:12px;font-family:monospace;line-height:2'>
              <span style='color:#7a83a8'>Age</span>              <span style='color:#dde3f5;float:right'>{age}</span><br>
              <span style='color:#7a83a8'>Gender</span>          <span style='color:#dde3f5;float:right'>{gender}</span><br>
              <span style='color:#7a83a8'>Tenure</span>          <span style='color:#dde3f5;float:right'>{tenure} mo</span><br>
              <span style='color:#7a83a8'>Contract</span>        <span style='color:#dde3f5;float:right'>{contract}</span><br>
              <span style='color:#7a83a8'>Subscription</span>    <span style='color:#dde3f5;float:right'>{subscription}</span><br>
              <span style='color:#7a83a8'>Usage Freq</span>      <span style='color:#dde3f5;float:right'>{usage_freq}/mo</span><br>
              <span style='color:#7a83a8'>Total Spend</span>     <span style='color:#dde3f5;float:right'>${total_spend}</span><br>
              <span style='color:#7a83a8'>Support Calls</span>   <span style='color:#dde3f5;float:right'>{support_calls}</span><br>
              <span style='color:#7a83a8'>Payment Delay</span>   <span style='color:#dde3f5;float:right'>{payment_delay}d</span><br>
              <span style='color:#7a83a8'>Last Interact</span>   <span style='color:#dde3f5;float:right'>{last_interact}d ago</span><br>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")
        st.subheader("📊 Feature Contributions")
        st.markdown(
            "<p style='color:#7a83a8;font-size:12px'>How each feature pushed this customer's score up or down</p>",
            unsafe_allow_html=True)
        fig_bar = make_feature_bar(input_df, model)
        st.pyplot(fig_bar, use_container_width=True)
        plt.close()


# ════════════════════════════════════════════════════════
# TAB 2 — BATCH PREDICTION
# ════════════════════════════════════════════════════════
with tab2:
    st.subheader("📂 Batch Prediction — Upload CSV")
    st.markdown("""
    <p style='color:#7a83a8;font-size:13px'>
      Upload a CSV with columns matching the model's feature set.<br>
      Required columns (already scaled/encoded same as training):
    </p>
    """, unsafe_allow_html=True)

    pill_html = "".join(
        f"<span class='feature-pill'>{f}</span>" for f in FEATURES)
    st.markdown(f"<div>{pill_html}</div>", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    uploaded = st.file_uploader("Drop CSV here", type=['csv'])

    if uploaded:
        try:
            batch_df = pd.read_csv(uploaded)
            batch_df.columns = batch_df.columns.str.strip()
            missing_cols = [c for c in FEATURES if c not in batch_df.columns]

            if missing_cols:
                st.error(f"❌ Missing columns: {missing_cols}")
            else:
                X_batch = batch_df[FEATURES]
                probs   = model.predict_proba(X_batch)[:, 1]
                preds   = (probs >= 0.5).astype(int)

                batch_df['Churn_Probability'] = probs.round(4)
                batch_df['Churn_Prediction']  = preds
                batch_df['Risk_Level'] = pd.cut(
                    probs, bins=[0, 0.4, 0.65, 1.0],
                    labels=['Low', 'Medium', 'High'])

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Total Customers",   len(batch_df))
                c2.metric("Predicted Churners", int(preds.sum()))
                c3.metric("Churn Rate",         f"{preds.mean()*100:.1f}%")
                c4.metric("Avg Churn Prob",     f"{probs.mean()*100:.1f}%")

                st.markdown("<br>", unsafe_allow_html=True)
                st.dataframe(
                    batch_df[['Churn_Probability', 'Risk_Level', 'Churn_Prediction']
                             + FEATURES].head(50),
                    use_container_width=True)

                csv_out = batch_df.to_csv(index=False).encode()
                st.download_button(
                    "⬇️ Download Predictions CSV",
                    data=csv_out,
                    file_name="churn_predictions.csv",
                    mime="text/csv")
        except Exception as e:
            st.error(f"Error processing file: {e}")
    else:
        st.info("👆 Upload a preprocessed CSV (same scaling as training data) to run batch predictions.")


# ════════════════════════════════════════════════════════
# TAB 3 — MODEL INFO
# ════════════════════════════════════════════════════════
with tab3:
    st.subheader("📖 Model Card")
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("""
        **Algorithm:** Logistic Regression  
        **Solver:** lbfgs · **C:** 1.0 · **max_iter:** 1000  
        **Train Size:** 51,500 samples (80%)  
        **Test Size:** 12,875 samples (20%)  
        **Stratified Split:** Yes (preserves 47.4% churn ratio)  
        **Cross-Validation:** 5-Fold Stratified  
        """)

        st.markdown("**Performance Metrics**")
        metrics_data = {
            "Metric": ["Accuracy", "Precision", "Recall", "F1 Score", "AUC-ROC", "CV-AUC"],
            "Retained": ["82.7%", "83.9%", "82.7%", "83.3%", "—", "—"],
            "Churned":  ["82.5%", "81.1%", "82.3%", "81.7%", "—", "—"],
            "Overall":  ["82.5%", "82.5%", "82.5%", "82.5%", "0.9023", "0.9038 ± 0.0037"]
        }
        st.dataframe(pd.DataFrame(metrics_data), use_container_width=True, hide_index=True)

    with col_b:
        st.markdown("**Why Logistic Regression was chosen over RF / GBM:**")
        st.markdown("""
        | Model | AUC | CV-std | Verdict |
        |---|---|---|---|
        | Logistic Regression | 0.9023 | 0.0037 | ✅ Generalizes |
        | Random Forest | 1.0000 | 0.0000 | ⚠️ Overfit |
        | Gradient Boosting | 0.9998 | 0.0000 | ⚠️ Overfit |
        """)

        st.markdown("**Top Churn Drivers (LR Coefficients):**")
        coef_df = pd.DataFrame({
            'Feature': ['Payment Delay', 'Support Calls', 'Tenure', 'Age', 'Usage Frequency', 'Gender'],
            'Coefficient': [1.889, 1.031, 0.595, 0.269, -0.522, -0.569],
            'Direction': ['↑ Risk', '↑ Risk', '↑ Risk', '↑ Risk', '↓ Risk', '↓ Risk']
        })
        st.dataframe(coef_df, use_container_width=True, hide_index=True)

        st.info("ℹ️ A positive coefficient = feature increases churn probability when its scaled value increases.")

    st.markdown("---")
    st.markdown("""
    <p style='color:#7a83a8;font-size:12px;text-align:center'>
      Customer Churn Prediction · Logistic Regression · sklearn · Streamlit deployment
    </p>
    """, unsafe_allow_html=True)
