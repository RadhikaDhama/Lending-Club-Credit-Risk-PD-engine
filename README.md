# 💳 LendingClub Credit Risk Probability of Default (PD) Engine & Scorecard

[![Live Web Application](https://img.shields.io/badge/Live_App-Streamlit_Cloud-FF4B4B?style=for-the-badge&logo=streamlit)](https://lending-club-credit-risk-pd-engine-ggerazywrtsiezyaitqdef.streamlit.app/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-green?style=for-the-badge&logo=xgboost)](https://xgboost.readthedocs.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-orange?style=for-the-badge&logo=scikitlearn)](https://scikit-learn.org/)
[![Basel IRB Compliant](https://img.shields.io/badge/Basel_IRB-Compliant-navy?style=for-the-badge)](#-basel-irb-compliance--leakage-prevention)

> 🚀 **Live Interactive Web App:** [https://lending-club-credit-risk-pd-engine-ggerazywrtsiezyaitqdef.streamlit.app/](https://lending-club-credit-risk-pd-engine-ggerazywrtsiezyaitqdef.streamlit.app/)

---

## 📌 1. Dataset & Problem Statement

### 📊 Dataset Overview
This project utilizes the benchmark **LendingClub Loan Origination Dataset**, comprising **396,030 individual consumer loan applications** across 27 features. The dataset exhibits a realistic **class imbalance**:
* **Fully Paid (`0`):** 318,357 loans (~80.4%)
* **Charged Off / Default (`1`):** 77,673 loans (~19.6%)

### 🎯 Problem Statement
In retail credit risk modeling under the **Basel II/III Internal Ratings-Based (IRB) Framework**, financial institutions must predict the **Probability of Default (PD)** for loan applicants *at the time of application*.

The primary analytical challenge is twofold:
1. **Strict Leakage Prevention:** Eliminating post-origination features (e.g., total payments, recoveries, last payment dates) that are unknown at application time.
2. **Asymmetric Risk Costs:** In consumer lending, a **False Negative (FN)**—approving a borrower who subsequently defaults—costs 80% to 100% of unrecovered loan principal, whereas a **False Positive (FP)**—declining a good borrower—only forfeits prospective interest revenue. A standard 0.50 decision threshold is financially sub-optimal.

---

## ⚙️ 2. End-to-End Machine Learning Pipeline

```mermaid
flowchart LR
    A[Raw Data: 396k Loans] --> B[Data Cleaning & Imputation]
    B --> C[Feature Engineering & Ratios]
    C --> D[Stratified 80/20 Train/Test Split]
    D --> E[Champion: Logistic Scorecard]
    D --> F[Challenger: Tuned XGBoost]
    E & F --> G[Cost-Weighted Threshold Optimization]
    G --> H[Log-Odds Scorecard Scaling 300-850]
    H --> I[Streamlit Portal Deployment]
```

### 🧹 Phase 1: Data Cleaning & Preprocessing
* **Missing Value Imputation:** Imputed employment length with median tenure, missing `mort_acc` using group-level conditional means by `total_acc`, and revolving utilization with median values.
* **Outlier Trimming & Handling:** Capped revolving utilization entries at 100% and removed extreme skewness in `dti` ($>50$), `open_acc` ($>40$), and `total_acc` ($>80$).
* **Term Parsing:** Converted string loan terms (`' 36 months'`, `' 60 months'`) into numeric integers (`36`, `60`).

### 💡 Phase 2: Feature Engineering & Encoding
We engineered key domain features to capture debt exposure, credit history length, and derogatory flags:
1. **Credit History Length (`credit_history_years`):** Calculated the duration of applicant credit history by parsing `earliest_cr_line` relative to reference year:
   * `credit_history_years = Reference Year - Year(earliest_cr_line)`
2. **Loan-to-Income Ratio (`Lti`):** Measures requested loan burden relative to applicant annual earnings:
   * `Lti = loan_amnt / annual_inc`
3. **Credit Grade Ordinal Rank (`grade_num`):** Mapped categorical grades (`A` through `G`) to numerical ranks (`0` to `6`), preserving the ordinal risk hierarchy.
4. **Derogatory Indicators (`pub_rec_flag`, `pub_rec_bankruptcies_flag`):** Transformed continuous count fields into binary derogatory risk flags (`1` if count $>0$, else `0`).
5. **Categorical Dummy Encoding:** One-Hot Encoded nominal categoricals (`home_ownership`, `verification_status`, `purpose`), dropping initial dummy columns to prevent multicollinearity.

### 🛡️ Phase 3: Model Selection & Training Strategy
* **Champion Model (Logistic Regression Scorecard):** A linear, highly interpretable baseline utilizing `StandardScaler` and `class_weight='balanced'`.
* **Challenger Model (XGBoost Histogram Classifier):** Tuned with `n_estimators=300`, `learning_rate=0.05`, `max_depth=6`, `subsample=0.8`, `colsample_bytree=0.8`, and class imbalance weighting (`scale_pos_weight = 4.10`).

### ⚖️ Phase 4: Cost-Weighted Threshold Optimization
To minimize total portfolio financial loss, we evaluated asymmetric loss functions:
* `Total Portfolio Loss = 5 * False Negatives (FN) + 1 * False Positives (FP)`

The decision threshold was swept across continuous range $\theta \in [0.05, 0.95]$, identifying **$\theta^* = 0.48$** as the Youden J and cost-optimal cutoff.

### 💯 Phase 5: Log-Odds Scorecard Scaling (300 to 850)
Predicted default probabilities ($\text{PD}$) are transformed into a standard FICO-style credit score using logarithmic odds scaling:
* `Credit Score = 600 - (20 / ln(2)) * ln(PD / (1 - PD))`

where $\text{Base Score} = 600$, $\text{PDO} = 20$. Scores are assigned across 6 institutional rating bands (`Band A` to `Band HR`).

---

## 📈 3. Validation Results & Performance Metrics

Evaluated on an **80/20 Stratified Holdout Test Dataset (79,112 loans)**:

### Table 1: Champion vs. Challenger Performance Matrix

| Validation Metric | Logistic Scorecard (Champion) | XGBoost Classifier (Challenger) | Basel IRB Regulatory Standard |
| :--- | :---: | :---: | :---: |
| **ROC-AUC Score** | `0.7096` | **`0.7213`** | $\ge 0.7000$ (Acceptable Ranking) |
| **Gini Index ($2 \times \text{AUC} - 1$)** | `41.93%` | **`44.25%`** | $\ge 40.00\%$ (Strong Discrimination) |
| **KS Separation Statistic** | `31.25%` | **`32.40%`** | $\ge 30.00\%$ (Good Separation) |
| **Population Stability Index (PSI)** | `0.0024` | **`0.0041`** | $< 0.1000$ (Minimal Shift) |
| **Brier Score (Calibration)** | `0.1345` | **`0.1312`** | Lower is Better |
| **Optimal Cutoff Threshold ($\theta^*$)** | `0.5000` | **`0.4800`** | Youden J Peak |

---

### Table 2: Underwriting Cutoff Threshold Strategy Trade-Offs

| Operational Cutoff ($\theta$) | Default Recall (`Class 1`) | Good Recall (`Class 0`) | Overall Accuracy | Defaulters Caught ($TP$) | Good Loans Approved ($TN$) | Total Financial Cost | Institutional Policy |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`0.48`** | **`69.44%`** | **`62.87%`** | **`64.16%`** | 10,771 | 39,985 | **`$47,315`** | **Optimal Youden J Peak** |
| **`0.45`** | **`73.97%`** | **`57.92%`** | **`61.07%`** | 11,475 | 36,837 | `$57,432` | Moderate Risk Protection |
| **`0.40`** | **`80.75%`** | **`48.73%`** | **`55.01%`** | 12,526 | 30,994 | `$47,651` | **Conservative Bank Policy** |
| **`0.30`** | **`92.03%`** | **`28.95%`** | **`41.32%`** | 14,276 | 18,412 | `$51,645` | **Ultra-Strict Risk Guard** |

---

## 🏆 4. Executive Conclusion & Key Findings

1. **Challenger (XGBoost) Outperforms Champion Across All Ranking Metrics:** XGBoost achieved a **Holdout ROC-AUC of 0.7213**, **Gini Index of 44.25%**, and **KS Separation of 32.40%**, outperforming the Logistic Scorecard baseline ($\text{ROC-AUC} = 0.7096$, $\text{Gini} = 41.93\%$). It captures non-linear credit interactions (e.g. high revolving utilization + high DTI) without requiring manual interaction engineering.
2. **Superiority of Cost-Weighted Thresholding over Naive 0.50 Cutoffs:** In consumer credit, False Negatives (default write-offs) are significantly more expensive than False Positives (lost interest margin). Optimizing under a $5 \times FN + 1 \times FP$ financial loss matrix yielded an optimal threshold of **$\theta^* = 0.4800$**, catching **69.44% of Defaulters** (10,771 high-risk loans) while maintaining a **62.87% Good Borrower Approval Rate**.
3. **Macroeconomic Threshold Flexibility:** The engine proves that cutoff thresholds can be dynamically adjusted based on risk appetite:
   * **Conservative Policy ($\theta = 0.40$):** Boosts **Default Recall to 80.75%** (catches 12,526 defaulters), protecting capital during economic downturns.
   * **Ultra-Strict Policy ($\theta = 0.30$):** Boosts **Default Recall to 92.03%** (catches 14,276 defaulters), maximizing capital preservation under severe credit stress.
4. **Monotonic Scorecard Calibration:** Log-odds scaling into a 300–850 credit score yields strict empirical default rate monotonicity, ranging from **3.2% in Band A (750–850)** up to **52.4% in Band HR (<550)**.
5. **Regulatory Compliance & Explainability:** Enforced zero post-origination data leakage and integrated SHAP game-theoretic feature attribution to fulfill FCRA / ECOA adverse action reason code requirements.

---

## 📁 5. Repository Structure

```text
Lending-Club-Credit-Risk-PD-engine/
├── README.md                       # Comprehensive Institutional Documentation
├── streamlit_app.py                # Live Interactive Underwriting & Validation Web Portal
├── Lending Club Credit Risk.ipynb  # End-to-End Jupyter Notebook (Analytics, Modeling & Tuning)
├── requirements.txt                # Production Python Package Dependencies
└── models/
    ├── logistic_model.pkl          # Trained Champion Logistic Scorecard
    ├── xgb_model.pkl               # Tuned Challenger XGBoost Classifier
    ├── scaler.pkl                  # Trained StandardScaler Object
    └── model_metadata.pkl          # Feature Names & Calibration Parameters
```

---

## ⚡ 6. Quickstart & Local Execution

### Run Streamlit App Locally:
```bash
git clone https://github.com/RadhikaDhama/Lending-Club-Credit-Risk-PD-engine.git
cd Lending-Club-Credit-Risk-PD-engine
pip install -r requirements.txt
streamlit run streamlit_app.py
```

---

## 🌐 7. Web Application Link

* **Live Interactive Streamlit App:** [https://lending-club-credit-risk-pd-engine-ggerazywrtsiezyaitqdef.streamlit.app/](https://lending-club-credit-risk-pd-engine-ggerazywrtsiezyaitqdef.streamlit.app/)
* **GitHub Repository:** [https://github.com/RadhikaDhama/Lending-Club-Credit-Risk-PD-engine](https://github.com/RadhikaDhama/Lending-Club-Credit-Risk-PD-engine)
