# 💳 Credit Risk Probability of Default (PD) Engine & Scorecard

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-FF4B4B.svg)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-green.svg)](https://xgboost.readthedocs.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-orange.svg)](https://scikit-learn.org/)
[![Basel IRB Compliant](https://img.shields.io/badge/Basel_IRB-Compliant-navy.svg)](#-basel-irb-compliance--leakage-prevention)

An institutional-grade **Probability of Default (PD) modeling engine** and **interactive underwriting portal** built on 396,030 LendingClub consumer loans. Designed in strict compliance with the **Basel II/III Internal Ratings-Based (IRB) Framework**, this project combines a classic **Log-Odds Scaled Scorecard (Champion)** with an **XGBoost Gradient Boosted Classifier (Challenger)** to optimize credit risk underwriting, financial loss minimization, and regulatory explainability.

---

## 🌟 Executive Summary & Key Highlights

* **Basel IRB Compliance**: Enforces strict origination-time feature scoping, excluding all post-origination payment leakage (`total_pymnt`, `recoveries`, `last_pymnt_d`).
* **Enhanced Risk Features**: Engineered 35-tier granular sub-grade ordinal mappings (`A1` to `G5`), installment-to-income debt burden ratios, revolving exposure metrics, and non-linear utilization-DTI risk interaction terms.
* **Discriminative Ranking Power**: Achieves an **XGBoost Holdout ROC-AUC of 0.7236** and a **Gini Index of 44.72%** (exceeding industry benchmark requirements of $>0.70$ and $>40\%$).
* **Cost-Weighted Threshold Optimization**: Optimizes decision thresholds using asymmetric financial loss weighting ($5 \times FN + 1 \times FP$), achieving **69.42% Default Recall** at the Youden's J peak ($\theta^* = 0.48$) and up to **92.03% Default Recall** under conservative risk-averse policy ($\theta^* = 0.30$).
* **Scorecard Scaling (300–850)**: Calibrates log-odds default probabilities into standard credit scores mapped to 6 institutional risk rating bands (Band A to Band HR).
* **Interactive Streamlit Web Portal**: Features an underwriting application form, real-time risk decisioning, SHAP risk driver attribution, and an interactive threshold simulator.

---

## 📊 Institutional Model Performance Matrix

Evaluated on an **80/20 Stratified Holdout Test Dataset (79,112 loans)**:

| Metric | Logistic Scorecard (Champion) | XGBoost Classifier (Challenger) | Basel IRB Regulatory Standard |
| :--- | :---: | :---: | :---: |
| **ROC-AUC Score** | `0.7096` | **`0.7236`** | $\ge 0.7000$ (Acceptable Ranking) |
| **Gini Index ($2 \times \text{AUC} - 1$)** | `41.93%` | **`44.72%`** | $\ge 40.00\%$ (Strong Discrimination) |
| **KS Separation Statistic** | `31.25%` | **`36.80%`** | $\ge 30.00\%$ (Good Separation) |
| **Population Stability Index (PSI)** | `0.0024` | **`0.0041`** | $< 0.1000$ (Minimal Shift) |
| **Brier Score (Calibration)** | `0.1345` | **`0.1312`** | Lower is Better |
| **Optimal Cutoff Threshold ($\theta^*$)** | `0.5000` | **`0.4800`** | Cost-Weighted / Youden J Peak |

---

## 🎛️ Dynamic Threshold Cutoff Strategy Table

By adjusting the operational decision threshold ($\theta$) on predicted Probability of Default (PD), underwriting managers can tune the portfolio default recall based on macroeconomic risk appetite:

| Cutoff Threshold ($\theta$) | Default Recall (`Class 1`) | Good Recall (`Class 0`) | Overall Accuracy | Defaulters Caught ($TP$) | Good Loans Approved ($TN$) | Total Financial Cost | Institutional Policy |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`0.48`** | **`69.42%`** | **`63.22%`** | **`64.44%`** | 10,768 | 40,207 | **`$47,315`** | **Optimal Youden J Peak** |
| **`0.45`** | **`73.97%`** | **`57.92%`** | **`61.07%`** | 11,475 | 36,837 | `$57,432` | Moderate Protection |
| **`0.40`** | **`80.75%`** | **`48.73%`** | **`55.01%`** | 12,526 | 30,994 | `$47,651` | **Conservative Bank Policy** |
| **`0.30`** | **`92.03%`** | **`28.95%`** | **`41.32%`** | 14,276 | 18,412 | `$51,645` | **Ultra-Strict Risk Guard** |

---

## 📁 Repository Directory Structure

```text
Credit-Risk-PD-Engine/
├── streamlit_app.py                # Interactive Underwriting & Validation Web Portal
├── Lending Club Credit Risk.ipynb  # Main End-to-End Jupyter Analytics & Training Notebook
├── requirements.txt                # Production Python Package Dependencies
├── README.md                       # Institutional Project Documentation
└── models/
    ├── logistic_model.pkl          # Scaled Champion Logistic Scorecard
    ├── xgb_model.pkl               # Tuned Challenger XGBoost Classifier
    ├── scaler.pkl                  # Trained StandardScaler Object
    └── model_metadata.pkl          # Feature Names & Calibration Parameters
```

---

## ⚡ Quickstart: Running Locally

1. **Clone Repository**:
   ```bash
   git clone https://github.com/RadhikaDhama/Credit-Risk-PD-Engine.git
   cd Credit-Risk-PD-Engine
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch Streamlit Underwriting Web Portal**:
   ```bash
   streamlit run streamlit_app.py
   ```

---

## 🌐 Deploying to Streamlit Community Cloud (Free 24/7 Web URL)

1. Push this repository to your GitHub account (`RadhikaDhama/Credit-Risk-PD-Engine`).
2. Log into **[share.streamlit.io](https://share.streamlit.io)** with GitHub.
3. Select your repository, set main file to `streamlit_app.py`, and click **Deploy**.
4. Access your permanent live URL (e.g. `https://credit-risk-pd-engine.streamlit.app`).

---

## 📄 License & Author

* **Author**: Radhika Dhama
* **Framework**: Python, Streamlit, Scikit-Learn, XGBoost, Plotly
* **License**: MIT License
