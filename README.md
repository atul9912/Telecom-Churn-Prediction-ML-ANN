# Smart Telecom Churn Prediction & Revenue Protection System
### Using Machine Learning and a Basic Artificial Neural Network (ANN)

> BTech 3rd Year – Machine Learning & Deep Learning Project
> Atul · Roorkee Institute of Technology (RIT), Roorkee · Department of CSE · Faculty: Mr. Vikas Arora

---

## Overview

This project predicts whether a telecom customer will **stay (Active)** or **leave (Churned)** using the *Telco X* customer dataset (31,789 records × 23 columns).

It implements and compares:

* a **Dummy baseline**
* **Logistic Regression**
* **Decision Tree**
* **Random Forest**
* **K-Nearest Neighbours** (optional)
* a **basic feed-forward ANN** built with TensorFlow/Keras

and adds one extra business feature, **Revenue-Aware Retention Prioritization**, which combines predicted churn probability with the service revenue in each record to show which customers a retention team should look at first.

The project follows the assignment rules strictly: no target leakage, preprocessing fitted on training data only, stratified splitting, the same test records for every model, and model choice based on **Churned-class recall and F1-score**, not accuracy alone.

---

## Project Motivation

Winning a new customer usually costs more than keeping an existing one, so telecom companies want to find customers who may leave *before* they leave. A model that only says "yes/no" is not enough: the business also needs to know **how likely** churn is and **where the revenue at stake is highest**. This project was built to learn:

* how to prepare real data for classification without leakage
* how to evaluate models fairly with the right metrics
* how a small neural network is built, trained and validated
* how to turn model output into a practical business decision

---

## Dataset

| Item | Detail |
| --- | --- |
| File | `telco x modeling data.xlsx` (Worksheet `Sheet1`) |
| Size | 31,789 rows × 23 columns (verified by the notebook when it runs) |
| Target | `churn` → **Active = 0**, **Churned = 1** (positive class) |

| Feature group | Columns |
| --- | --- |
| Customer | `gender`, `age` |
| Plan and device | `tariff`, `handset` |
| Usage and billing | `dropped_calls`, `peak_mins`, `peak_rate`, `bill_peak`, `offpeak_mins`, `offpeak_rate`, `bill_offpeak` |
| Additional services | `gadget_A` … `gadget_D` |
| Service revenue | `gadget_A_revenues` … `gadget_D_revenues` |
| Special columns | `customer_id`, `data_known`, `retention` |

**Columns excluded from the model inputs**

| Column | Reason |
| --- | --- |
| `customer_id` | Identifier only, not customer behaviour |
| `retention` | Directly encodes churn (T = Active, F = Churned) → **target leakage** |
| `data_known` | Only says whether the churn label exists |
| 20 rows with missing `churn` | Correct class unknown; saved separately, not used for training/testing |

> The dataset is not included in this repository. Put it in `data/` (see `data/README.md`).

---

## Preprocessing

1. Separate records with a missing churn label.
2. Convert the target to 0/1.
3. Drop `customer_id`, `retention`, `data_known`.
4. Treat impossible ages as missing.
5. **Split first** (stratified): 20 % test, then the remaining 80 % → 80 % train / 20 % validation (≈ 64 % / 16 % / 20 % overall).
6. Fit preprocessing on **training data only**:
   * numeric: median imputation (+ missing-value indicator), standard scaling for LR, KNN and ANN
   * categorical: most-frequent imputation + one-hot encoding

Missing values (for example `age`) are **imputed, not deleted**, so no customers are lost.

---

## Models and Training

| Model | Input scaling | Tuned on validation set |
| --- | --- | --- |
| Dummy (most frequent) | no | – |
| Logistic Regression | yes | `C` |
| Decision Tree | no | `max_depth`, `min_samples_leaf` |
| Random Forest (200 trees) | no | `max_depth`, `min_samples_leaf` |
| KNN (optional) | yes | `n_neighbors` |

Settings are chosen by the best **validation F1-score for the Churned class**. The test set is used **once**, at the end.

---

## ANN Architecture

```
Input Layer:    one node per processed feature
Hidden Layer 1: 64 neurons (ReLU)
Hidden Layer 2: 32 neurons (ReLU)
Output Layer:   1 neuron  (Sigmoid)  → probability of churn
```

| Component | Choice |
| --- | --- |
| Loss | Binary Cross-Entropy |
| Optimizer | Adam (learning rate 0.001) |
| Epochs / batch size | up to 100 / 64 |
| Overfitting control | EarlyStopping on `val_loss` (patience 10, best weights restored) |

Only `Dense` layers are used (no CNN / RNN / LSTM), as required by the instructor.

---

## Unique Feature: Revenue-Aware Retention Prioritization

```
available revenue = bill_peak + bill_offpeak + gadget_A..D_revenues
revenue exposure  = predicted churn probability × available revenue
```

| Risk tier | Rule (assumed, adjustable) |
| --- | --- |
| High | probability ≥ 0.70 |
| Medium | 0.40 ≤ probability < 0.70 |
| Low | probability < 0.40 |

| Priority group | Meaning |
| --- | --- |
| P1 | High risk and high value (top 25 % revenue of training data) |
| P2 | High risk, or medium risk and high value |
| P3 | Medium risk, lower value |
| P4 | Low risk – monitor only |

**Important cautions**

* Predicted probability ≠ actual churn.
* Revenue here is only what is recorded in this dataset, **not** company revenue; the billing period is not stated, so the score is for **relative ranking only**.
* Exposure is a ranking aid, **not** a guaranteed financial loss.
* `retention` is never used; feature importance shows association, **not** causation.

---

## Results

The notebook computes every number when you run it. **No results are written by hand.**

After running the notebook, open `outputs/RESULTS_SUMMARY.md` and paste its content here:

<!-- PASTE RESULTS HERE -->

Other generated files:

| File | Content |
| --- | --- |
| `outputs/model_comparison_test.csv` | Final test-set table for all models |
| `outputs/model_selection_validation.csv` | Validation results, overfitting gap, recommended model |
| `outputs/model_settings.csv` | Fixed and tuned model settings |
| `outputs/retention_priority_list.csv` | Customers ranked by revenue exposure |
| `outputs/prepared_modelling_dataset.csv` | Cleaned modelling data with split label |
| `outputs/figures/*.png` | Confusion matrices, ANN curves, feature importance, comparison, capture curve |
| `outputs/Project_Report.docx` | Concise project report with the real results |

---

## Model Evaluation

For every model: accuracy, precision, recall, F1-score, confusion matrix and classification report. The main metrics are **Churned-class recall and F1-score**:

* **False Negative** (churner predicted Active): the customer leaves unnoticed – usually the costly error.
* **False Positive** (Active customer flagged): an unnecessary retention offer.

---

## Error Analysis

Like examining misclassified images in a digit-recognition project, the notebook (Section 6.4) splits test customers into TP / FP / FN / TN for the recommended model and compares their average usage and billing values, to see which kinds of customers the model finds hard.

---

## Limitations

* The model learns patterns in **one historical dataset**; it does not prove why customers churn and does not guarantee future behaviour.
* Results come from a single train / validation / test split.
* Revenue exposure is a ranking aid, and the risk cut-offs are business assumptions.
* Fairness (for example use of `age` and `gender`) should be reviewed before any real use.

---

## Possible Improvements

* K-fold cross-validation for more stable scores
* Decision-threshold tuning to raise Churned recall
* Class weights, or a deeper search of ANN settings
* Calibrated probabilities and SHAP-based explanations
* Re-training the model regularly on newer customer data

*(Not in this assignment's scope: CNN/RNN/LSTM, clustering, dashboards.)*

---

## Technologies Used

* Python
* Pandas, NumPy
* Matplotlib, Seaborn
* Scikit-learn
* TensorFlow / Keras
* python-docx (optional, for the generated report)

---

## How to Run

**Google Colab (easiest)**

1. Upload `Telecom_Churn_ML_ANN_Project.ipynb` to Colab.
2. Runtime → **Run all** (upload `telco x modeling data.xlsx` when asked).

**Local**

```bash
git clone <your-repo-url>
cd Telecom-Churn-Prediction-ML-ANN
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# put "telco x modeling data.xlsx" inside the data/ folder
jupyter notebook Telecom_Churn_ML_ANN_Project.ipynb
```

---

## Repository Structure

```
Telecom-Churn-Prediction-ML-ANN/
│
├── Telecom_Churn_ML_ANN_Project.ipynb   # Main notebook (all 13 sections)
├── README.md                            # Project documentation
├── requirements.txt                     # Python packages
├── LICENSE                              # MIT license
├── .gitignore
├── data/                                # Put the dataset here
│   └── README.md
└── outputs/                             # Created/filled when the notebook runs
    └── figures/
```

---

## Assignment Mapping

| Assessment component | Section in notebook |
| --- | --- |
| Data preparation and feature engineering | 2–3 |
| Traditional ML model development | 4 |
| Model evaluation and comparison | 5, 6.3, 8 |
| Basic ANN development and training | 6 |
| ANN vs ML comparison | 8, 8.1 |
| Business recommendations | 7, 9 |
| Theory questions (19) | 10 |
| Compliance audit (automatic checks) | 11 |
| Project report | 12 |

---

## Key Learning Outcomes

* Preventing target leakage and fitting preprocessing on training data only
* Stratified splitting and fair model comparison
* Choosing metrics that match the business problem (recall and F1 for churners)
* Building, training and validating a basic ANN with EarlyStopping
* Detecting overfitting with validation data
* Turning predictions into a revenue-aware retention plan, with honest limitations

---

## Author

**Atul** – B.Tech CSE, Roorkee Institute of Technology (RIT), Roorkee
