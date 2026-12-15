# Day 7 – XGBoost Model Visualization and Analysis

## 1. Project Overview

**Project:** Odisha Cyclone Intelligence  
**Day:** 7  
**Objective:** Visualize and analyze the performance of the XGBoost cyclone wind speed prediction model.

The objective of Day 7 was to understand model predictions, prediction errors, feature importance, and cyclone-wise performance.

## 2. Visualizations Completed

The following visualizations were generated:

1. Actual vs Predicted Wind Speed
2. XGBoost Prediction Error Distribution
3. Random Forest vs XGBoost vs Persistence Baseline
4. XGBoost Feature Importance
5. Worst Performing Cyclones

## 3. Model Performance

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | 6.7053 | 10.1935 | 0.8041 |
| XGBoost | 5.6635 | 8.4397 | 0.8657 |
| Persistence Baseline | 7.0468 | 12.7263 | 0.6947 |

XGBoost achieved the best overall performance among the three approaches.

Compared with Random Forest:
- MAE improved by 15.54%.
- RMSE improved by 17.20%.

## 4. Prediction Error Analysis

- Mean Error: -1.0177 knots
- Mean Absolute Error: 5.6635 knots
- Maximum Error: 41.0558 knots
- Minimum Error: -42.9442 knots

The model slightly overestimates wind speed on average. However, some individual predictions have considerably larger errors.

## 5. Feature Importance Analysis

The most influential features were:

1. wind_speed_kt
2. previous_wind_3h
3. distance_from_land
4. NEWDELHI_PRES
5. wind_change_6h

Current wind speed and previous wind speed were the two most influential features.

Feature importance represents model usage, not physical causation.

## 6. Cyclone-wise Performance Analysis

- Total test cyclones: 34
- Average cyclone-wise MAE: 4.001 knots
- Lowest cyclone MAE: 1.030 knots
- Highest cyclone MAE: 10.902 knots

The cyclone-wise analysis showed that model performance varies across individual cyclones.

The three highest-error cyclones were:
- 1991113N10091
- 1987030N06089
- 2013324N07103

## 7. Key Findings

1. XGBoost outperformed Random Forest and the persistence baseline on the shared test set.
2. Most prediction errors were concentrated around zero.
3. Historical wind speed was the most influential model feature.
4. Some individual cyclones had substantially higher prediction errors.
5. Stronger cyclone observations deserve further investigation.

## 8. Limitations

- Some historical wind and pressure observations are missing.
- Model performance varies across cyclones.
- Extreme prediction errors remain.
- Historical test performance does not establish operational forecasting reliability.
- The model is an experimental historical-analysis model, not an operational cyclone warning or forecasting system.

## 9. Day 7 Conclusion

Day 7 successfully completed the visualization and performance analysis of the XGBoost cyclone prediction model.

The generated visualizations provide insights into prediction accuracy, error distribution, feature importance, and cyclone-wise model performance.

**Day 7 Status: Completed**