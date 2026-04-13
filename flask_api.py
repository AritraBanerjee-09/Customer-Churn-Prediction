"""
============================================================
  Customer Churn Prediction — Flask REST API
============================================================
  Run with:  python flask_api.py
  Base URL:  http://localhost:5000

  Endpoints:
    GET  /               → Health check + model info
    POST /predict        → Single prediction (JSON)
    POST /predict/batch  → Batch prediction (JSON array)
    GET  /model/info     → Model metadata & features
============================================================
"""

from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
import pickle
import json
import os
from datetime import datetime

app = Flask(__name__)

# ── LOAD MODEL ──────────────────────────────────────────
BASE  = os.path.dirname(__file__)
MODEL = pickle.load(open(os.path.join(BASE, 'churn_model.pkl'), 'rb'))
META  = json.load(open(os.path.join(BASE, 'model_meta.json')))
FEATURES      = META['features']
FEATURE_STATS = META['feature_stats']

# ── HELPERS ─────────────────────────────────────────────
def scale_value(val, col):
    """Apply the same Z-score scaling used during training."""
    s = FEATURE_STATS[col]
    return (val - s['mean']) / s['std']

def risk_level(prob):
    if prob >= 0.65: return "HIGH"
    if prob >= 0.40: return "MEDIUM"
    return "LOW"

def encode_row(data: dict) -> pd.DataFrame:
    """
    Accepts raw human-readable input and returns a scaled feature DataFrame.

    Expected keys:
      age (int), gender (str: Male/Female),
      tenure (int, months), contract (str: Monthly/Quarterly/Annual),
      subscription (str: Basic/Premium/Standard),
      usage_frequency (int), total_spend (float),
      last_interaction (int, days), support_calls (int),
      payment_delay (int, days avg)
    """
    gender_enc   = 1 if str(data.get('gender', 'Male')).title() == 'Male' else 0
    contract_enc = {"Monthly": 0, "Quarterly": 1, "Annual": 2}.get(
                       str(data.get('contract', 'Monthly')).title(), 0)
    sub  = str(data.get('subscription', 'Basic')).title()
    sub_basic    = 1 if sub == 'Basic'    else 0
    sub_premium  = 1 if sub == 'Premium'  else 0
    sub_standard = 1 if sub == 'Standard' else 0

    row = {
        'Age':              scale_value(float(data.get('age', 30)),             'Age'),
        'Gender':           scale_value(float(gender_enc),                      'Gender'),
        'Tenure':           scale_value(float(data.get('tenure', 12)),          'Tenure'),
        'Usage Frequency':  scale_value(float(data.get('usage_frequency', 10)),'Usage Frequency'),
        'Support Calls':    scale_value(float(data.get('support_calls', 2)),    'Support Calls'),
        'Payment Delay':    scale_value(float(data.get('payment_delay', 5)),    'Payment Delay'),
        'Contract Length':  scale_value(float(contract_enc),                   'Contract Length'),
        'Total Spend':      scale_value(float(data.get('total_spend', 400)),    'Total Spend'),
        'Last Interaction': scale_value(float(data.get('last_interaction', 10)),'Last Interaction'),
        'Sub_Basic':        scale_value(float(sub_basic),                       'Sub_Basic'),
        'Sub_Premium':      scale_value(float(sub_premium),                     'Sub_Premium'),
        'Sub_Standard':     scale_value(float(sub_standard),                    'Sub_Standard'),
    }
    return pd.DataFrame([row], columns=FEATURES)

def make_prediction(input_df):
    prob  = float(MODEL.predict_proba(input_df)[0, 1])
    pred  = int(prob >= 0.5)
    coef  = MODEL.coef_[0]
    vals  = input_df.values[0]
    contribs = {f: round(float(c*v), 4)
                for f, c, v in zip(FEATURES, coef, vals)}
    top_drivers = sorted(contribs.items(), key=lambda x: abs(x[1]), reverse=True)[:5]
    return prob, pred, contribs, top_drivers


# ── ROUTES ──────────────────────────────────────────────

@app.route('/', methods=['GET'])
def health():
    """Health check + API overview."""
    return jsonify({
        "status": "ok",
        "service": "Customer Churn Prediction API",
        "model": "LogisticRegression",
        "auc": META['model_auc'],
        "accuracy": META['model_accuracy'],
        "f1": META['model_f1'],
        "features": FEATURES,
        "endpoints": {
            "GET  /":               "Health check",
            "POST /predict":        "Single prediction",
            "POST /predict/batch":  "Batch predictions",
            "GET  /model/info":     "Model metadata"
        },
        "timestamp": datetime.utcnow().isoformat() + "Z"
    })


@app.route('/model/info', methods=['GET'])
def model_info():
    """Return model metadata and feature statistics."""
    return jsonify({
        "model": "LogisticRegression",
        "sklearn_params": {
            "C": 1.0, "solver": "lbfgs",
            "max_iter": 1000, "random_state": 42
        },
        "performance": {
            "auc_roc":   META['model_auc'],
            "accuracy":  META['model_accuracy'],
            "f1_score":  META['model_f1'],
            "cv_auc":    0.9038,
            "cv_std":    0.0037
        },
        "features": FEATURES,
        "feature_stats": FEATURE_STATS,
        "coefficients": {
            f: round(float(c), 4)
            for f, c in zip(FEATURES, MODEL.coef_[0])
        },
        "intercept": round(float(MODEL.intercept_[0]), 4)
    })


@app.route('/predict', methods=['POST'])
def predict_single():
    """
    Single customer churn prediction.

    Request body (JSON):
    {
      "age": 35,
      "gender": "Female",
      "tenure": 24,
      "contract": "Monthly",
      "subscription": "Basic",
      "usage_frequency": 8,
      "total_spend": 300,
      "last_interaction": 15,
      "support_calls": 5,
      "payment_delay": 12
    }
    """
    if not request.is_json:
        return jsonify({"error": "Request must be JSON"}), 400

    data = request.get_json()

    # Validate required fields
    required = ['age', 'gender', 'tenure', 'contract', 'subscription',
                'usage_frequency', 'total_spend', 'last_interaction',
                'support_calls', 'payment_delay']
    missing = [k for k in required if k not in data]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 422

    try:
        input_df = encode_row(data)
        prob, pred, contribs, top_drivers = make_prediction(input_df)

        return jsonify({
            "prediction": {
                "will_churn":        bool(pred),
                "churn_probability": round(prob, 4),
                "risk_level":        risk_level(prob),
                "confidence":        f"{max(prob, 1-prob)*100:.1f}%"
            },
            "feature_contributions": contribs,
            "top_5_drivers": [
                {"feature": f, "contribution": c,
                 "direction": "increases_risk" if c > 0 else "decreases_risk"}
                for f, c in top_drivers
            ],
            "recommendation": (
                "Immediate retention action required."  if prob >= 0.65 else
                "Monitor and send re-engagement offer." if prob >= 0.40 else
                "Customer is stable. Consider upsell."
            ),
            "input_received": data,
            "timestamp": datetime.utcnow().isoformat() + "Z"
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/predict/batch', methods=['POST'])
def predict_batch():
    """
    Batch prediction for multiple customers.

    Request body (JSON):
    {
      "customers": [ {...customer1...}, {...customer2...}, ... ]
    }
    """
    if not request.is_json:
        return jsonify({"error": "Request must be JSON"}), 400

    data = request.get_json()
    customers = data.get('customers', [])

    if not customers:
        return jsonify({"error": "customers array is empty"}), 422
    if len(customers) > 10000:
        return jsonify({"error": "Batch limit is 10,000 customers"}), 422

    results = []
    errors  = []

    for i, cust in enumerate(customers):
        try:
            input_df = encode_row(cust)
            prob, pred, _, top_drivers = make_prediction(input_df)
            results.append({
                "index":             i,
                "customer_id":       cust.get('customer_id', f'cust_{i}'),
                "will_churn":        bool(pred),
                "churn_probability": round(prob, 4),
                "risk_level":        risk_level(prob),
                "top_driver":        top_drivers[0][0] if top_drivers else None
            })
        except Exception as e:
            errors.append({"index": i, "error": str(e)})

    probs_all = [r['churn_probability'] for r in results]
    return jsonify({
        "summary": {
            "total":           len(customers),
            "processed":       len(results),
            "errors":          len(errors),
            "predicted_churn": sum(1 for r in results if r['will_churn']),
            "churn_rate":      f"{sum(r['will_churn'] for r in results)/max(len(results),1)*100:.1f}%",
            "avg_probability": round(np.mean(probs_all), 4) if probs_all else 0,
            "high_risk_count": sum(1 for r in results if r['risk_level'] == 'HIGH'),
            "medium_risk_count": sum(1 for r in results if r['risk_level'] == 'MEDIUM'),
            "low_risk_count":  sum(1 for r in results if r['risk_level'] == 'LOW'),
        },
        "predictions": results,
        "errors": errors,
        "timestamp": datetime.utcnow().isoformat() + "Z"
    })


# ── RUN ─────────────────────────────────────────────────
if __name__ == '__main__':
    print("=" * 55)
    print("  Customer Churn Prediction — Flask API")
    print("=" * 55)
    print(f"  Model   : LogisticRegression (AUC={META['model_auc']})")
    print(f"  Features: {len(FEATURES)}")
    print(f"  URL     : http://localhost:5000")
    print("=" * 55)
    app.run(debug=True, host='0.0.0.0', port=5000)
