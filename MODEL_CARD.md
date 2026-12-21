# Model Card: DeliveryIQ Late-Risk Classifier v1

## 1. Intended Use
Warn QuickBite operations and customers at checkout when an order has a high risk of arriving more than 30 minutes late.

This is a decision-support warning, not a guaranteed delivery estimate.

## 2. Prediction Moment
Immediately after checkout. Only information available at checkout is used.

## 3. Training Data
- Dataset: `data/delivery_orders.csv`
- Total records: 300 fictional QuickBite orders.
- Split: Stratified 60% training, 20% validation, 20% test.
- Random state: 42.

## 4. Features and Leakage Prevention

Checkout-safe features:
- `distance_km`
- `item_count`
- `estimated_prep_mins`
- `is_rainy`
- `is_peak_hour`
- `estimated_total_mins` (derived feature)

Feature engineering formula:

`estimated_total_mins = estimated_prep_mins + 2 * distance_km`

Excluded columns:
- `order_id`: Identifier, not a predictive feature.
- `actual_prep_mins`: Unavailable at checkout.
- `delivery_mins`: Only known after delivery.

## 5. Baseline and Candidate Model Results

Validation metrics at the default prediction threshold of 0.50:

| Model | Precision | Recall | F1 |
|---|---:|---:|---:|
| DummyClassifier | 0.00 | 0.00 | 0.00 |
| LogisticRegression | 0.60 | 0.43 | 0.50 |
| DecisionTree (depth 2) | 0.62 | 0.71 | 0.67 |
| RandomForest (depth 5) | 0.62 | 0.71 | 0.67 |

All seven configurations were evaluated. The selected model is `DecisionTreeClassifier(max_depth=2)`, which achieved the highest validation F1 score, tied with the best RandomForest configuration.

## 6. Validation Threshold Analysis

The selected Decision Tree was evaluated at five probability cutoffs:

| Threshold | Precision | Recall | F1 |
|---|---:|---:|---:|
| 0.25 | 0.625 | 0.714 | 0.667 |
| 0.30 | 0.625 | 0.714 | 0.667 |
| 0.35 | 0.625 | 0.714 | 0.667 |
| 0.40 | 0.625 | 0.714 | 0.667 |
| 0.50 | 0.625 | 0.714 | 0.667 |

All tested cutoffs produced identical validation metrics. The application uses 0.25 as its selected cutoff based on the deterministic tie-breaking rule. It did not outperform the other tested cutoffs.

## 7. Final Held-Out Test Results

The selected model and cutoff were evaluated on the separate test set.

- Selected model: DecisionTree (max_depth=2)
- Selected cutoff: 0.25
- Precision: 0.600
- Recall: 0.429
- F1: 0.500

### Test Confusion Matrix

| | Predicted On-Time | Predicted Late |
|---|---:|---:|
| Actual On-Time | 51 (TN) | 2 (FP) |
| Actual Late | 4 (FN) | 3 (TP) |

Interpretation:
- TN: 51 orders correctly identified as on-time.
- FP: 2 on-time orders incorrectly received a late warning.
- FN: 4 genuinely late orders were missed.
- TP: 3 late orders correctly received a warning.

The test set contained only 60 orders, including 7 late orders. These results should therefore be interpreted cautiously.

## 8. Chosen Cutoff and Reason

The application uses a probability cutoff of 0.25.

A lower cutoff can identify more potentially late orders, reducing false negatives, but may increase false positives and unnecessary customer vouchers or operational interventions.

A higher cutoff may reduce false positives but can miss genuinely late orders, potentially resulting in cold food and dissatisfied customers.

The tested thresholds produced identical validation metrics, so 0.25 is a selected operating setting rather than a proven optimal cutoff.

## 9. Limitations and Risks

- The dataset contains only 300 fictional orders.
- The validation and