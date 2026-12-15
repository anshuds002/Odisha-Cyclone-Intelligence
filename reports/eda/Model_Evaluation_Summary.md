                    # Day 5 – Random Forest Model Development

A Random Forest Regression model was developed to predict cyclone wind speed 12 hours ahead.

The dataset contained 3,295 observations from 170 unique cyclones. A cyclone-wise train-test split was performed, resulting in 2,740 training observations and 555 testing observations. No cyclone overlap occurred between the two datasets.

### Model Performance

The Random Forest model achieved:

- MAE: 6.7053 knots
- RMSE: 10.1935 knots
- R²: 0.8041

A persistence baseline, which assumes that the current wind speed remains unchanged for the next 12 hours, was also evaluated.

The baseline achieved an MAE of 7.0468 knots, RMSE of 12.7263 knots and R² of 0.6947.

The Random Forest model performed better than the persistence baseline across all three evaluation metrics.

### Feature Importance

Current wind speed was the most influential feature, with an importance of approximately 77.30%. Distance from land was the second most influential feature at approximately 12.58%.

These findings indicate that current cyclone intensity and geographical position contributed substantially to the model's predictions.

### Conclusion

The initial Random Forest model demonstrated promising performance in predicting cyclone wind speed 12 hours ahead. However, additional validation, error analysis and model comparison are required before considering it reliable for practical use.

This model is an experimental historical-data prediction model and is not an official cyclone forecasting or early-warning system.