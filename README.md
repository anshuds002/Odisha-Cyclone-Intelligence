# 🌪️ Odisha Cyclone Intelligence

**A Data Science and Machine Learning Project for Historical Cyclone Analysis and 12-Hour-Ahead Wind Speed Prediction**

## 📌 Project Overview

Odisha Cyclone Intelligence is a Data Science and Machine Learning project focused on analyzing historical tropical cyclone data, with particular attention to the Odisha coastal region of India.

The project aims to study historical cyclone behaviour, wind intensity, atmospheric pressure, geographical movement, and changes in wind speed over time.

Machine Learning models are developed to predict cyclone wind speed 12 hours ahead using historical meteorological observations and engineered features.

The project demonstrates the application of data science techniques to historical cyclone analysis and predictive modelling.

## 🎯 Project Objectives

- Analyze historical cyclone tracks affecting the Odisha region.
- Study the relationship between wind speed and atmospheric pressure.
- Understand cyclone movement and geographical patterns.
- Perform Exploratory Data Analysis (EDA).
- Engineer meaningful meteorological and geographical features.
- Generate historical wind-speed and pressure lag features.
- Predict cyclone wind speed 12 hours ahead.
- Train and evaluate Machine Learning models.
- Compare model performance using appropriate evaluation metrics.

## 📊 Dataset

**Primary Data Source:** IBTrACS (International Best Track Archive for Climate Stewardship).

IBTrACS provides historical tropical cyclone observations collected from different meteorological agencies.

The project uses cyclone information such as:

- Cyclone identification (SID)
- Cyclone name
- Observation date and time
- Latitude
- Longitude
- Wind speed
- Atmospheric pressure
- Distance from land
- Storm movement information

The dataset was processed and filtered for the project's regional cyclone analysis.

## ⚙️ Project Workflow

The project follows these major stages:

### 1. Data Collection
- Collected historical tropical cyclone observations from IBTrACS.
- Identified relevant cyclone records for regional analysis.

### 2. Data Preprocessing
- Cleaned and processed the raw dataset.
- Handled missing values.
- Selected relevant meteorological and geographical columns.
- Prepared cyclone observations for analysis.

### 3. Exploratory Data Analysis (EDA)
- Analyzed historical cyclone tracks.
- Studied wind-speed distributions.
- Examined atmospheric pressure patterns.
- Investigated the relationship between wind speed and pressure.
- Created visualizations to understand cyclone behaviour.

### 4. Feature Engineering
Created 15 input features, including:

- Current wind speed.
- Previous wind speed at 3-hour intervals.
- Previous wind speed at 6-hour intervals.
- Current atmospheric pressure.
- Previous pressure at 3-hour intervals.
- Previous pressure at 6-hour intervals.
- Wind-speed changes.
- Latitude and longitude.
- Distance from land.
- Month-based cyclical features.
- Hour-based cyclical features.

### 5. Temporal Feature Validation
- Identified irregular time intervals in historical cyclone observations.
- Replaced simple row-based lag generation with exact timestamp-based matching.
- Validated 3-hour and 6-hour historical features.
- Checked target alignment.
- Performed feature leakage checks.

### 6. Target Creation
Created the target variable:

`target_wind_12h`

This represents cyclone wind speed 12 hours after the current observation.

### 7. Model Training
Trained the following approaches:

- Random Forest Regressor
- XGBoost Regressor
- Persistence Baseline

### 8. Model Evaluation
Evaluated model performance using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

### 9. Model Comparison
Compared Random Forest and XGBoost against the persistence baseline using the same test observations.

## 🧠 Machine Learning Models

### Random Forest Regressor

Random Forest is an ensemble learning algorithm that combines multiple decision trees to generate predictions.

It was used to predict cyclone wind speed 12 hours ahead.

### XGBoost Regressor

XGBoost is a gradient boosting algorithm that builds decision trees sequentially to improve prediction performance.

It was used as the second Machine Learning model for cyclone wind-speed prediction.

### Persistence Baseline

The persistence baseline assumes that the future wind speed will remain equal to the current observed wind speed.

It provides a reference point to evaluate whether the Machine Learning models improve upon a simple prediction approach.

## 📈 Final Model Performance

The following results were obtained after correcting temporal lag-feature generation and retraining both Machine Learning models.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | 6.6296 | 10.0968 | 0.8078 |
| **XGBoost** | **5.6768** | **8.4548** | **0.8652** |
| Persistence Baseline | 7.0468 | 12.7263 | 0.6947 |

*Note: MAE and RMSE are measured in knots.*

### 🏆 Best Performing Model: XGBoost

XGBoost achieved the best performance among the evaluated models.

Key results:

- MAE: 5.6768 knots
- RMSE: 8.4548 knots
- R²: 0.8652
- MAE improvement over persistence baseline: 19.44%
- RMSE improvement over persistence baseline: 33.56%

The evaluation used:

- Training observations: 2,740
- Testing observations: 555
- Training cyclones: 136
- Testing cyclones: 34

The cyclone-grouped train-test split ensured that the test cyclones were not included in the training dataset.

## 🔍 Feature Importance

The corrected XGBoost model identified the following features among its most influential inputs:

| Feature | Importance |
|---|---:|
| Current Wind Speed | 0.392603 |
| Previous Wind Speed (3h) | 0.267268 |
| Distance from Land | 0.094365 |
| Atmospheric Pressure | 0.061102 |
| Wind Change (6h) | 0.057070 |
| Previous Wind Speed (6h) | 0.029529 |

These values represent the model's feature importance scores. They indicate model reliance, not necessarily causal relationships.

## 📉 Model Evaluation Visualizations

The project generates visualizations to evaluate and understand model performance.

These include:

- Actual vs. Predicted Wind Speed
- Model Error Comparison
- R² Score Comparison
- Prediction Error Distribution
- Feature Importance Comparison

The generated evaluation files are stored in:

`reports/model_evaluation/`

## 🛠️ Technologies Used

**Programming Language**
- Python

**Data Analysis**
- Pandas
- NumPy

**Data Visualization**
- Matplotlib
- Seaborn

**Machine Learning**
- Scikit-learn
- XGBoost

**Model Management**
- Joblib

**Development Environment**
- Visual Studio Code
- Jupyter Notebook

**Version Control**
- Git
- GitHub

## 📁 Project Structure

```text
Odisha_Cyclone_Intelligence/
│
├── dashboard/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── random_forest_cyclone_model_corrected.joblib
│   └── xgboost_cyclone_model_corrected.joblib
│
├── notebooks/
│   ├── day4_create_features.py
│   ├── day4_add_motion_time_features.py
│   ├── day4_prepare_ml_dataset.py
│   ├── day5_random_forest.py
│   ├── day6_xgboost.py
│   ├── day8_temporal_feature_audit.py
│   ├── day8_full_target_audit.py
│   ├── day8_feature_leakage_audit.py
│   └── day9_compare_corrected_models.py
│
├── reports/
│   └── model_evaluation/
│
├── src/
│
├── venv/
│
├── README.md
└── requirements.txt
```

*Note: This is a high-level project structure. The actual files and subfolders may vary as development continues.*

## ⚠️ Limitations

- Historical cyclone datasets may contain missing meteorological observations.
- Prediction accuracy may vary across different cyclone intensity categories.
- Extreme cyclone intensity changes can be difficult to predict.
- The model is trained on historical observations and is not a real-time forecasting system.
- The model's predictions should not replace official meteorological forecasts or emergency warnings.

## 🚀 Future Improvements

The project can be extended through the following improvements:

- Develop an interactive cyclone intelligence dashboard.
- Create district-level Odisha coastal risk visualizations.
- Integrate additional meteorological and environmental variables.
- Explore LSTM and other time-series forecasting techniques.
- Evaluate the model on additional independent cyclone datasets.
- Integrate real-time cyclone observations.
- Explore cyclone intensity classification and risk analysis.

## 👨‍💻 Author

**MCA Student | Aspiring Data Scientist**

This project demonstrates practical experience in:

- Data Collection and Preprocessing
- Exploratory Data Analysis
- Data Visualization
- Feature Engineering
- Temporal Data Validation
- Machine Learning
- Model Evaluation
- Predictive Analytics

---

## 📌 Disclaimer

This project is developed for academic, learning, and portfolio purposes. It is intended for historical cyclone analysis and experimental wind-speed prediction. It is not an official cyclone forecasting or early-warning system.

**Data Source:** IBTrACS – International Best Track Archive for Climate Stewardship.