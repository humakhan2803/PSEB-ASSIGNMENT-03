# Model Card: DeliveryIQ Late-Risk Classifier v1

## 1. Intended Use

DeliveryIQ is a machine learning application designed to warn QuickBite operations teams and customers at checkout when an order has a high risk of arriving more than 30 minutes late.

The application is intended to support early decision-making, operational planning, and customer communication.

This is a decision-support warning, not a guaranteed delivery estimate.

## 2. Prediction Moment

The prediction is made immediately after checkout.

Only information available at checkout is used to generate predictions. Information that becomes available after delivery is excluded to prevent data leakage.

## 3. Training Data

- Dataset: `data/delivery_orders.csv`
- Total records: 300 fictional QuickBite orders.
- Target variable: `is_late`
- Classification task: Binary classification.
- Split: Stratified 60% training, 20% validation, and 20% test.
- Random state: 42.

The dataset is fictional and is intended for educational demonstration, not direct production deployment.

## 4. Features and Leakage Prevention

### Checkout-safe features

The following features are used:

- `distance_km`
- `item_count`
- `estimated_prep_mins`
- `is_rainy`
- `is_peak_hour`
- `estimated_total_mins` (derived feature)

### Feature engineering

The estimated total time is calculated using:

`estimated_total_mins = estimated_prep_mins + 2 * distance_km`

This feature uses only information available at checkout.

### Excluded columns

The following columns are excluded:

- `order_id`: Identifier, not a predictive feature.
- `actual_prep_mins`: Actual preparation time is unavailable at checkout.
- `delivery_mins`: Actual delivery duration is only known after delivery.
- `is_late`: Target variable, not an input feature.

Excluding future information prevents data leakage and ensures that predictions are based on information available at the prediction moment.

## 5. Data Splitting and Preprocessing

The dataset is divided into training, validation, and test sets using stratified splitting with `random_state=42`.

The split is performed before fitting preprocessing transformations.

The preprocessing pipeline uses:

- `SimpleImputer` for missing-value handling.
- `OneHotEncoder` for categorical features.
- `StandardScaler` for numerical features.
- `ColumnTransformer` to apply transformations to the appropriate columns.
- `Pipeline` to combine preprocessing and model training.

Preprocessing is fitted on training data only and then applied to validation and test data.

## 6. Baseline and Candidate Model Results

The DummyClassifier baseline was compared with real classification models on the same validation split.

Validation metrics at the default prediction threshold of 0.50:

| Model | Precision | Recall | F1 |
|---|---:|---:|---:|
| DummyClassifier | 0.00 | 0.00 | 0.00 |
| LogisticRegression | 0.60 | 0.43 | 0.50 |
| DecisionTree (depth 2) | 0.62 | 0.71 | 0.67 |
| RandomForest (depth 5) | 0.62 | 0.71 | 0.67 |

All seven configurations were evaluated.

The selected model is `DecisionTreeClassifier(max_depth=2)`, which achieved the highest validation F1 score, tied with the best RandomForest configuration.

The Decision Tree was selected as the final model for its simpler structure and easier interpretation.

## 7. Validation Threshold Analysis

The selected Decision Tree was evaluated at five probability cutoffs:

| Threshold | Precision | Recall | F1 |
|---|---:|---:|---:|
| 0.25 | 0.625 | 0.714 | 0.667 |
| 0.30 | 0.625 | 0.714 | 0.667 |
| 0.35 | 0.625 | 0.714 | 0.667 |
| 0.40 | 0.625 | 0.714 | 0.667 |
| 0.50 | 0.625 | 0.714 | 0.667 |

All tested cutoffs produced identical validation metrics.

The application uses 0.25 as its selected cutoff based on the deterministic tie-breaking rule. This cutoff did not outperform the other tested cutoffs.

## 8. Final Held-Out Test Results

The selected model and cutoff were evaluated on the separate test set.

- Selected model: DecisionTree (max_depth=2)
- Selected cutoff: 0.25
- Precision: 0.600
- Recall: 0.429
- F1 score: 0.500

### Test Confusion Matrix

| Actual / Predicted | Predicted On-Time | Predicted Late |
|---|---:|---:|
| Actual On-Time | 51 (TN) | 2 (FP) |
| Actual Late | 4 (FN) | 3 (TP) |

### Interpretation

- True Negatives (TN): 51 orders were correctly identified as on-time.
- False Positives (FP): 2 on-time orders incorrectly received a late warning.
- False Negatives (FN): 4 genuinely late orders were missed.
- True Positives (TP): 3 late orders correctly received a warning.

The test set contained only 60 orders, including 7 late orders. Therefore, these metrics should be interpreted cautiously.

### Error Analysis

The model produced two false-positive predictions and four false-negative predictions on the held-out test set.

False positives may lead to unnecessary warnings, customer concern, or operational interventions.

False negatives are more concerning because genuinely late orders may not receive an early warning.

These errors demonstrate why predictions should be reviewed alongside actual delivery information rather than treated as guaranteed outcomes.

## 9. Chosen Cutoff and Reason

The application uses a probability cutoff of 0.25.

A lower cutoff can identify more potentially late orders, reducing false negatives, but may increase false positives and unnecessary customer vouchers or operational interventions.

A higher cutoff may reduce false positives but can miss genuinely late orders, potentially resulting in cold food and dissatisfied customers.

The tested thresholds produced identical validation metrics, so 0.25 is a selected operating setting rather than a proven optimal cutoff.

## 10. Limitations and Risks

- The dataset contains only 300 fictional orders.
- The validation and test sets are relatively small, so reported metrics may vary with different samples.
- The dataset may not represent real delivery operations.
- Real delivery outcomes can depend on traffic, restaurant workload, road conditions, weather, and unexpected events.
- Model performance may decline if delivery patterns or input data distributions change.
- The model has not been tested for fairness across geographic areas, restaurants, or demographic subgroups.
- Subgroup performance should be evaluated before real-world deployment.
- Predictions are probabilities and should not be treated as certain outcomes.

## 11. Responsible Use and When NOT to Use ML

DeliveryIQ should support human decision-making rather than automatically penalize customers, drivers, or restaurants.

The model should NOT be used:

- As a guaranteed delivery-time promise.
- To automatically penalize or rank delivery drivers.
- To deny refunds or compensation without reviewing actual order records.
- When input data is missing, invalid, or outside the training data range.
- As the only basis for important operational or customer-service decisions.

Human review should remain part of important decisions involving customers, restaurants, and delivery staff.

## 12. Example of When NOT to Use ML

If a customer reports that an order was delivered late, the model's earlier prediction should not be used to reject the complaint.

The actual delivery record and relevant circumstances should be reviewed instead.

A model prediction is not proof of what happened during an order.

## 13. Fairness and Monitoring

The current dataset does not contain sufficient information to establish fairness across different locations, restaurants, or customer groups.

Before real-world deployment:

- Evaluate performance across different geographic areas and restaurant categories.
- Monitor false-positive and false-negative rates.
- Check for changes in input data and prediction patterns.
- Review customer and operational feedback.
- Investigate performance differences between groups where suitable and ethically collected data is available.

The model should be monitored regularly and retrained only after proper evaluation.

## 14. Future Improvements

- Train and validate on a larger dataset containing real delivery records.
- Evaluate model performance across different locations, weather conditions, and peak hours.
- Collect more representative training data.
- Monitor false positives and false negatives after deployment.
- Retrain the model when delivery patterns or data distributions change.
- Evaluate subgroup fairness and model reliability before production use.
- Improve feature engineering using additional checkout-safe information.

## 15. Final Model Summary

| Item | Selected Configuration |
|---|---|
| Application | DeliveryIQ |
| Task | Binary classification |
| Target | `is_late` |
| Selected model | DecisionTreeClassifier |
| Maximum tree depth | 2 |
| Probability cutoff | 0.25 |
| Validation F1 | 0.667 |
| Test F1 | 0.500 |
| Dataset size | 300 fictional orders |

DeliveryIQ demonstrates an end-to-end machine learning workflow with leakage-aware feature selection, preprocessing, model comparison, threshold selection, saved pipeline, input validation, and a Streamlit interface.

It is an educational decision-support prototype and requires further validation on real-world data before production use.
