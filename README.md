# DeliveryIQ: QuickBite Late-Delivery Warning App

An end-to-end tabular machine learning app that predicts the risk of a late food delivery (more than 30 minutes) using only information available at checkout.

It is an educational decision-support tool. It gives a risk warning, not a guaranteed delivery time.

## 1. Features

- Leakage-safe machine learning pipeline.
- Baseline vs. real model comparison.
- Validation-based probability cutoff selection.
- Held-out test evaluation.
- Saved model pipeline using joblib.
- Pydantic input validation before prediction.
- Rejected-row logging for invalid batch uploads.
- Streamlit app for single and batch predictions.
- Downloadable batch prediction results.
- Model Card viewer.
- Automated tests using pytest.

## 2. Project Structure

```text
.
├── data/
│   ├── delivery_orders.csv
│   └── new_orders.csv
├── tests/
│   └── test_deliveryiq.py
├── pipeline.py
├── train.py
├── predict.py
├── app.py
├── MODEL_CARD.md
├── README.md
├── requirements.txt
└── .gitignore
```

The `artifacts/` directory is generated locally when scripts run. It contains the saved model and rejected-row log and is excluded from Git.

## 3. Setup

Python 3.12 is recommended.

```bash
git clone https://github.com/humakhan2803/PSEB-ASSIGNMENT-03.git
cd PSEB-ASSIGNMENT-03

python -m venv .venv

# Windows
.venv\Scripts\activate

pip install -r requirements.txt
```

## 4. Run the Project

Run training first to generate the saved model.

```bash
python train.py
python predict.py
python -m pytest -v tests
streamlit run app.py
```

The Streamlit app usually opens at:

`http://localhost:8501`

## 5. Problem Framing and Leakage Check

- **Target:** `is_late` (1 = delivery arrived more than 30 minutes late).
- **Checkout-safe features:** `distance_km`, `item_count`, `estimated_prep_mins`, `is_rainy`, and `is_peak_hour`.
- **Engineered feature:** `estimated_total_mins = estimated_prep_mins + 2 * distance_km`.

The following columns are excluded:

- `order_id`: identifier with no predictive meaning.
- `actual_prep_mins`: only known after kitchen preparation.
- `delivery_mins`: only known after delivery and directly related to the target.

## 6. Machine Learning Pipeline

- Stratified 60% train, 20% validation, and 20% test split.
- `random_state=42`.
- Numeric features use median imputation and standard scaling.
- Binary flags use most-frequent imputation and one-hot encoding.
- `ColumnTransformer` and `Pipeline` ensure preprocessing is fitted on training data only.

## 7. Models and Results

Seven model configurations were compared using the same validation split:

- DummyClassifier
- LogisticRegression
- DecisionTree with depth 2 and 3
- RandomForest with depth 3, 5, and unlimited depth

### Validation Results

| Model | Precision | Recall | F1 |
|---|---:|---:|---:|
| DummyClassifier | 0.00 | 0.00 | 0.00 |
| LogisticRegression | 0.60 | 0.43 | 0.50 |
| DecisionTree (depth 2) | 0.62 | 0.71 | 0.67 |
| RandomForest (depth 5) | 0.62 | 0.71 | 0.67 |

**Selected model:** `DecisionTreeClassifier(max_depth=2)`, selected for its simplicity and interpretability.

**Probability cutoff:** 0.25. The tested cutoffs from 0.25 to 0.50 produced identical validation metrics, so 0.25 is the chosen operating setting rather than a proven optimum.

### Held-Out Test Results

- Precision: 0.600
- Recall: 0.429
- F1-score: 0.500

| | Predicted On-Time | Predicted Late |
|---|---:|---:|
| Actual On-Time | 51 (TN) | 2 (FP) |
| Actual Late | 4 (FN) | 3 (TP) |

The test set contains 60 orders and only 7 late orders. Results should therefore be interpreted cautiously.

See `MODEL_CARD.md` for additional error analysis, subgroup checks, and limitations.

## 8. Input Validation

Pydantic validates each order before prediction.

| Feature | Validation Rule |
|---|---|
| distance_km | Greater than 0 and at most 50 |
| item_count | Whole number from 1 to 50 |
| estimated_prep_mins | From 1 to 120 |
| is_rainy | 0 or 1 |
| is_peak_hour | 0 or 1 |

Invalid batch rows are not scored. They are displayed in the app and logged to:

`artifacts/rejected_orders.csv`

The log includes a timestamp, source filename, row number, raw input, and rejection reason.

## 9. Streamlit App

The application includes:

- **Single Order Prediction:** estimates late-delivery probability from checkout information.
- **Batch CSV Prediction:** uploads and scores multiple orders.
- **Input Validation:** separates valid and rejected rows.
- **Rejected-Row Logging:** records invalid batch inputs.
- **Results Download:** allows users to download prediction results.
- **Probability Cutoff Slider:** default setting is 0.25.
- **Model Card Viewer:** displays model documentation inside the app.

Required batch CSV columns:

```text
distance_km, item_count, estimated_prep_mins, is_rainy, is_peak_hour
```

## 10. Testing and Verification

The project was tested using Python compilation, pytest, and manual Streamlit checks.

### Automated Tests

Command:

```bash
python -m py_compile app.py
python -m pytest -v tests
```

**Latest test result: 5 passed.**

Tests cover:

1. Training and fresh prediction.
2. Rejection of invalid order inputs.
3. Acceptance of valid boundary values.
4. Batch CSV prediction for valid rows.
5. Logging of rejected batch rows.

### Manual App Testing

The following checks were completed:

- Single-order prediction displayed a late-risk probability.
- High-risk and no-warning outcomes were displayed.
- Batch CSV with 6 valid orders scored all 6 rows.
- Batch prediction produced 2 late warnings in that test.
- Invalid batch CSV correctly separated 2 valid rows and 1 rejected row.
- Invalid distance value (`-5.0`) was rejected.
- Rejected input was recorded in `artifacts/rejected_orders.csv`.

These are checks on the supplied sample data, not guarantees of real-world performance.

## 11. Limitations and Responsible Use

- The dataset is small and fictional.
- Real-world performance may differ.
- Test recall is 0.429, meaning some genuinely late orders are missed.
- Fairness across areas and restaurants has not been established.
- Weather and seasonal changes may affect performance.
- Do not use predictions as the only basis for penalising drivers or rejecting customer complaints.
- Use direct calculations for deterministic business rules instead of machine learning.

See `MODEL_CARD.md` for the full model documentation, error analysis, and limitations.