- The validation and test sets are relatively small, so reported metrics may vary with different samples.
- The dataset is fictional and may not represent real delivery operations.
- Model performance may decline if traffic, weather, restaurant preparation times, or delivery patterns change.
- The model has not been tested for fairness across geographic areas, restaurants, or demographic subgroups.
- Subgroup performance should be evaluated before real-world deployment.
- Predictions are probabilities and should not be treated as certain outcomes.

## 10. Responsible Use and When NOT to Use ML

DeliveryIQ should support human decision-making rather than automatically penalize customers, drivers, or restaurants.

The model should NOT be used:
- As a guaranteed delivery-time promise.
- To automatically penalize or rank delivery drivers.
- To deny refunds or compensation without reviewing actual order records.
- When input data is missing, invalid, or outside the training data range.
- As the only basis for important operational decisions.

## 11. Example of When NOT to Use ML

If a customer reports that an order was delivered late, the model's earlier prediction should not be used to reject the complaint. The actual delivery record and relevant circumstances should be reviewed instead.

## 12. Future Improvements

- Train and validate on a larger dataset containing real delivery records.
- Evaluate model performance across different locations, weather conditions, and peak hours.
- Monitor false positives and false negatives after deployment.
- Retrain the model when delivery patterns or data distributions change.
- Collect more representative data before making high-impact operational decisions.
