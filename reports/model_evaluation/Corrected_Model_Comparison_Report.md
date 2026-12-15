# Odisha Cyclone Intelligence
## Corrected Model Comparison Report

### Dataset and Validation

- Total test observations: 555
- Test cyclones: 34
- Training cyclones: 136
- Cyclone overlap: 0
- Temporal feature audit: 100% matched
- Target alignment audit: 100% matched

### Model Performance

| Model                |     MAE |     RMSE |       R2 |
|:---------------------|--------:|---------:|---------:|
| Random Forest        | 6.62959 | 10.0968  | 0.807814 |
| XGBoost              | 5.67676 |  8.45476 | 0.865243 |
| Persistence Baseline | 7.04685 | 12.7263  | 0.694681 |

### Best Model

Best model based on MAE: **XGBoost**

XGBoost MAE improvement over persistence: 19.44%

XGBoost RMSE improvement over persistence: 33.56%

### Important Note

Feature importance indicates model reliance, not causation. Results represent performance on the held-out test cyclones and should not be interpreted as a guarantee of operational forecast accuracy.
