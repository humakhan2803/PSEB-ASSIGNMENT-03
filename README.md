# DeliveryIQ: QuickBite Late-Delivery Warning App

An end-to-end tabular machine learning app that predicts the risk of a late food delivery (more than 30 minutes) using only information available at checkout.

It is an educational decision-support tool. It gives a risk warning, not a guaranteed delivery time.

## 1. Features

- Leakage-safe pipeline (split first, then impute / encode / scale inside a `Pipeline`)
- Baseline vs. real model comparison on the same validation split
- Validation-based cutoff selection and a sealed test evaluation
- Saved pipeline (`joblib`) reloaded for prediction
- Pydantic input validation before every prediction
- Rejected-row logging for batch uploads
- Streamlit app: single-order prediction, batch CSV upload, results download, Model Card viewer
- Automated tests with pytest

## 2. Project Structure

```text
.
├── data/
│   ├── delivery_orders.csv      # 300 fictional QuickBite orders (training data)
│   └── new_orders.csv           # sample orders for batch prediction
├── tests/
│   └── test_deliveryiq.py
├── pipeline.py                  # features + preprocessing Pipeline + shared cutoff
├── train.py                     # split, model comparison, cutoff selection, test, save
├── predict.py                   # Pydantic validation + single/batch scoring
├── app.py                       # Streamlit UI
├── MODEL_CARD.md
├── README.md
├── requirements.txt
└── .gitignore
```

`artifacts/` (saved model and rejected-row log) is created when you run the scripts and is not committed to Git.

## 3. Setup

Python 3.12 is recommended.

```bash
git clone https://github.com/humakhan2803/PSEB-ASSIGNMENT-03.git
cd PSEB-ASSIGNMENT-03

python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

If the project files are inside a subfolder, `cd` into that folder before running the commands below.

## 4. Run

Run training first. It creates the saved model that prediction and the app need.

```bash
python train.py            # compares models, picks cutoff, evaluates on test, saves the model
python predict.py          # scores data/new_orders.csv with the saved model
python -m pytest -v tests  # runs tests
streamlit run app.py       # opens the app (usually http://localhost:8501)
```

## 5. Problem Framing and Leakage Check

- **Target (y):** `is_late` (1 = order arrived more than 30 minutes late)
- **Safe features (X):** `distance_km`, `item_count`, `estimated_prep_mins`, `is_rainy`, `is_peak_hour`, plus the engineered `estimated_total_mins = estimated_prep_mins + 2 * distance_km`
- **Rejected columns:**
  - `order_id`: identifier, no predictive meaning
  - `actual_prep_mins`: only known after the kitchen finishes (future information)
  - `delivery_mins`: only known after delivery (future information; it directly defines the target)

## 6. Pipeline

- Stratified split 60% train / 20% validation / 20% test, `random_state=42`, done before any fitting
- Numeric features (`distance_km`, `item_count`, `estimated_prep_mins`, `estimated_total_mins`): `SimpleImputer(median)` then `StandardScaler`
- Binary flags (`is_rainy`, `is_peak_hour`) treated as categorical: `SimpleImputer(most_frequent)` then `OneHotEncoder(handle_unknown="ignore")`
- Everything is combined with `ColumnTransformer` and `Pipeline`, so preprocessing is fitted on training data only

## 7. Models and Results

Seven configurations were compared on the same validation split: Dummy baseline, LogisticRegression, DecisionTree (depth 2 and 3), RandomForest (depth 3, 5 and None).

| Model (best per family) | Precision | Recall | F1 |
|---|---:|---:|---:|
| DummyClassifier | 0.00 | 0.00 | 0.00 |
| LogisticRegression | 0.60 | 0.43 | 0.50 |
| DecisionTree (depth 2) | 0.62 | 0.71 | 0.67 |
| RandomForest (depth 5) | 0.62 | 0.71 | 0.67 |

**Selected model:** `DecisionTreeClassifier(max_depth=2)` (highest validation F1, tied with the best RandomForest; chosen for simplicity and interpretability).

**Cutoff:** 0.25. All tested cutoffs (0.25 to 0.50) gave identical validation metrics, so 0.25 is a chosen operating setting, not a proven optimum.

**Held-out test result (cutoff 0.25):** precision 0.600, recall 0.429, F1 0.500.

| | Predicted On-Time | Predicted Late |
|---|---:|---:|
| Actual On-Time | 51 (TN) | 2 (FP) |
| Actual Late | 4 (FN) | 3 (TP) |

The test set has only 60 orders and 7 late orders, so these numbers are indicative only. See `MODEL_CARD.md` for error analysis, subgroup checks and limitations.

## 8. Input Validation

Pydantic checks every order before `predict_proba` is called.

| Feature | Rule |
|---|---|
| distance_km | greater than 0 and at most 50 |
| item_count | whole number from 1 to 50 |
| estimated_prep_mins | from 1 to 120 |
| is_rainy | 0 or 1 |
| is_peak_hour | 0 or 1 |

Invalid rows in a batch file are not scored. They are shown in the app and logged to `artifacts/rejected_orders.csv` with timestamp, source file, row number, raw input and reason.

## 9. Streamlit App

- **Single order:** enter the five checkout values and get the late probability and warning.
- **Batch CSV:** upload a CSV with columns `distance_km, item_count, estimated_prep_mins, is_rainy, is_peak_hour`. The app shows totals, scored rows, rejected rows, warnings, and a download button.
- **Cutoff slider:** default 0.25.
- **Model Card:** viewable inside the app.

## 10. Limitations and Responsible Use

- Small, fictional dataset; real-world performance may differ.
- Test recall is 0.429, so many genuinely late orders are missed.
- Fairness across areas and restaurants has not been tested; weather and seasonal drift are possible.
- Do not use ML for deterministic rules such as a delivery fee of `distance_km * PKR 50`. Use a direct calculation.
- Do not use a prediction as the only basis for penalising drivers or rejecting customer complaints.

See `MODEL_CARD.md` for the full discussion.
