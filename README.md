
# DeliveryIQ: QuickBite Late-Delivery Warning App

An end-to-end machine learning application that predicts the risk of late food delivery using checkout-time information.

DeliveryIQ is an educational decision-support application. It provides a late-delivery risk warning, not a guaranteed delivery-time estimate.

## 1. Project Overview

QuickBite wants to identify orders that may arrive more than 30 minutes late.

DeliveryIQ uses checkout-time order information to estimate late-delivery risk and help operations teams identify potentially delayed orders.

The application supports:
- Single-order prediction.
- Batch CSV prediction.
- Input validation using Pydantic.
- Rejected-row logging.
- Adjustable probability threshold.
- Downloadable prediction results.
- Model Card and model limitations.

## 2. Project Structure

```text
08_deliveryiq_starter/
│
├── data/
│   ├── delivery_orders.csv
│   └── new_orders.csv
│
├── artifacts/
│   ├── deliveryiq_v1.joblib
│   └── rejected_orders.csv
│
├── tests/
│   └── test_deliveryiq.py
│
├── pipeline.py
├── train.py
├── predict.py
├── app.py
├── MODEL_CARD.md
├── README.md
└── .gitignore
```

Generated artifacts are created when the training and prediction scripts run.

## 3. Technologies Used

- Python 3.12
- Pandas
- NumPy
- Scikit-learn
- Pydantic
- Joblib
- Streamlit
- Pytest

## 4. Dataset and Target

Dataset: `data/delivery_orders.csv`

The dataset contains 300 fictional QuickBite delivery orders.

Target variable:

`is_late`

The model predicts whether an order is likely to be late.

### Checkout-safe features

- `distance_km`
- `item_count`
- `estimated_prep_mins`
- `is_rainy`
- `is_peak_hour`
- `estimated_total_mins`

### Domain feature engineering

The application calculates:

`estimated_total_mins = estimated_prep_mins + 2 * distance_km`

### Leakage prevention

The following columns are excluded from model training:

- `order_id`: Identifier only.
- `actual_prep_mins`: Not available at checkout.
- `delivery_mins`: Only available after delivery.

This ensures the model uses information available at the prediction moment.

## 5. Machine Learning Pipeline

The preprocessing and model steps are combined using Scikit-learn Pipeline and ColumnTransformer.

### Numeric preprocessing

- SimpleImputer using median strategy.
- StandardScaler.

### Categorical preprocessing

- SimpleImputer using most-frequent strategy.
- OneHotEncoder with `handle_unknown="ignore"`.

### Model comparison

Seven configurations were evaluated:

- DummyClassifier baseline.
- LogisticRegression.
- DecisionTree with max_depth 2.
- DecisionTree with max_depth 3.
- RandomForest with max_depth 3.
- RandomForest with max_depth 5.
- RandomForest without a maximum depth.

The data was split using stratified sampling:

| Dataset | Percentage |
|---|---:|
| Training | 60% |
| Validation | 20% |
| Testing | 20% |

Random state: `42`

### Validation results

Metrics were calculated at the default prediction threshold of 0.50.

| Model | Precision | Recall | F1 |
|---|---:|---:|---:|
| DummyClassifier | 0.00 | 0.00 | 0.00 |
| LogisticRegression | 0.60 | 0.43 | 0.50 |
| DecisionTree (depth 2) | 0.62 | 0.71 | 0.67 |
| RandomForest (depth 5) | 0.62 | 0.71 | 0.67 |

Selected model:

`DecisionTreeClassifier(max_depth=2)`

The selected model achieved the highest validation F1 score, tied with the best RandomForest configuration.

## 6. Threshold Analysis

The selected model was evaluated on the validation set at five probability thresholds.

| Threshold | Precision | Recall | F1 |
|---|---:|---:|---:|
| 0.25 | 0.625 | 0.714 | 0.667 |
| 0.30 | 0.625 | 0.714 | 0.667 |
| 0.35 | 0.625 | 0.714 | 0.667 |
| 0.40 | 0.625 | 0.714 | 0.667 |
| 0.50 | 0.625 | 0.714 | 0.667 |

All tested thresholds produced identical validation metrics.

The selected application cutoff is `0.25`.

This is a chosen operating setting, not a demonstrated improvement over the other tested thresholds.

## 7. Final Test Evaluation

The final model and selected cutoff were evaluated on the held-out test set.

| Metric | Test Result |
|---|---:|
| Precision | 0.600 |
| Recall | 0.429 |
| F1 | 0.500 |

### Test Confusion Matrix

| | Predicted On-Time | Predicted Late |
|---|---:|---:|
| Actual On-Time | 51 (TN) | 2 (FP) |
| Actual Late | 4 (FN) | 3 (TP) |

Interpretation:

- TN = 51: Correctly identified on-time orders.
- FP = 2: On-time orders incorrectly flagged as late.
- FN = 4: Late orders missed by the model.
- TP = 3: Late orders correctly identified.

The test set contains only 60 records and 7 late orders. Results should be interpreted cautiously.

## 8. Input Validation and Rejected Rows

Pydantic validates checkout inputs before prediction.

Validation rules include:

| Feature | Validation |
|---|---|
| distance_km | Greater than 0 and at most 50 |
| item_count | Between 1 and 50 |
| estimated_prep_mins | Between 1 and 120 |
| is_rainy | 0 or 1 |
| is_peak_hour | 0 or 1 |

Invalid batch rows are rejected rather than scored.

Rejected records are logged in:

`artifacts/rejected_orders.csv`

The log includes:
- Timestamp.
- Source filename.
- Source row number.
- Raw input.
- Rejection reason.

## 9. Installation and Setup

Python 3.12 is recommended.

Create and activate a virtual environment if one is not already active.

Install the project requirements:

```bash
pip install -r week3/requirements.txt
```

If running commands directly from the assignment folder, activate the existing environment and use the commands below.

## 10. Run the Application

From the assignment folder:

### Train the model

```bash
python train.py
```

This compares candidate models, performs validation threshold analysis, evaluates the selected model on the held-out test set, and saves:

`artifacts/deliveryiq_v1.joblib`

### Run batch prediction

```bash
python predict.py
```

This loads the saved model and scores:

`data/new_orders.csv`

### Run tests

```bash
python -m pytest -v tests
```

### Launch Streamlit

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

`http://localhost:8501`

## 11. Application Features

### Single Order Prediction

Enter:
- Distance.
- Number of items.
- Estimated preparation time.
- Rainy weather indicator.
- Peak-hour indicator.

The app displays the predicted late probability and warning decision.

### Batch CSV Prediction

Upload a CSV containing the five required checkout-time columns.

The app displays:
- Total orders.
- Successfully scored orders.
- Rejected orders.
- Late warnings.
- Individual prediction results.

Prediction results can be downloaded as a CSV file.

### Model Card

The application includes the Model Card, covering intended use, data, model performance, cutoff selection, limitations, and responsible use.

## 12. Testing

The project includes automated tests for:

- Model training and fresh-process prediction.
- Invalid-order rejection.

Latest test result:

`2 passed`

## 13. Limitations and Responsible Use

- The dataset is small and fictional.
- Only a few late examples are available in validation and test data.
- Test recall is 0.429, meaning some genuinely late orders were missed.
- Real-world performance may differ.
- Area-level fairness checks are required before production use.
- Weather and seasonal changes may cause model drift.
- Predictions are risk estimates, not guarantees.

Do not use machine learning for deterministic delivery charges such as:

`distance_km * PKR 50`

Use a direct calculation for that business rule.

The model should not be the sole basis for operational or customer-impacting decisions.

## 14. Project Status

DeliveryIQ demonstrates an end-to-end tabular machine learning workflow:

- Feature engineering.
- Data preprocessing.
- Model comparison.
- Validation threshold analysis.
- Held-out test evaluation.
- Model serialization.
- Input validation.
- Batch inference.
- Streamlit deployment interface.
- Automated testing.
- Model documentation.
