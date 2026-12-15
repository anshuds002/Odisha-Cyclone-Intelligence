
# Odisha Cyclone Intelligence
## Day 6 - Model Evaluation Summary

### 1. Project Objective

Predict cyclone wind speed 12 hours ahead using historical
cyclone observations.

### 2. Dataset Information

- Dataset: odisha_ml_dataset.csv
- Total observations: 3295
- Unique cyclones: 170
- Features: 15
- Target: target_wind_12h

### 3. Train-Test Split

- Training observations: 2740
- Testing observations: 555
- Training cyclones: 136
- Testing cyclones: 34
- Cyclone overlap: 0

A cyclone-grouped split was used to avoid cyclone overlap
between training and testing.

### 4. Model Performance

                         MAE     RMSE      R2
Random Forest         6.7053  10.1935  0.8041
XGBoost               5.6635   8.4397  0.8657
Persistence Baseline  7.0468  12.7263  0.6947

### 5. XGBoost Improvement Over Random Forest

- MAE improvement: 15.54%
- RMSE improvement: 17.20%

### 6. Best Model

Based on the lowest test MAE, the best-performing model
is **XGBoost**.

### 7. Conclusion

XGBoost achieved better test performance than Random Forest
and the persistence baseline on this evaluation split.

The results indicate that recent wind history, current
wind speed and distance from land provide useful predictive
information.

### 8. Important Limitations

This is an experimental historical-analysis model.
It is not an operational cyclone forecasting or warning
system.

Performance on this single grouped test split does not
establish generalization to every future cyclone.

Further validation across different cyclone periods,
geographic regions and independent datasets is required.

Feature importance represents predictive contribution,
not causal influence.

### 9. Generated Files

- xgboost_cyclone_model.joblib
- xgboost_predictions.csv
- xgboost_evaluation.csv
- xgboost_feature_importance.csv
- model_comparison.csv
- model_comparison.png

### 10. Day 6 Status

XGBoost training, evaluation and comparison completed.
