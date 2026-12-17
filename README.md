# 🌪️ Odisha Cyclone Intelligence

### Historical Cyclone Analysis and 12-Hour-Ahead Wind Speed Prediction Using Machine Learning

## 📌 Project Overview

Odisha Cyclone Intelligence is a Data Science and Machine Learning project focused on analyzing historical tropical cyclone observations, with particular attention to the coastal region of Odisha, India.

The project investigates historical cyclone behaviour, wind intensity, atmospheric pressure, geographical movement, and changes in wind speed over time.

Machine Learning models are developed to predict cyclone wind speed 12 hours ahead using historical meteorological observations and engineered features.

The project demonstrates an end-to-end Data Science workflow, from data preprocessing and exploratory analysis to feature engineering, temporal validation, model training, and performance evaluation.

## 🎯 Project Objectives

- Analyze historical cyclone tracks relevant to Odisha.
- Study the relationship between wind speed and atmospheric pressure.
- Understand cyclone movement and geographical patterns.
- Perform Exploratory Data Analysis (EDA).
- Engineer meteorological and geographical features.
- Generate historical 3-hour and 6-hour lag features.
- Predict cyclone wind speed 12 hours ahead.
- Train and evaluate Machine Learning models.
- Compare model performance against a persistence baseline.

## 📊 Dataset

**Primary Data Source:** [IBTrACS – International Best Track Archive for Climate Stewardship](https://www.ncei.noaa.gov/products/international-best-track-archive)

IBTrACS provides historical tropical cyclone observations collected from meteorological agencies around the world.

The project uses relevant variables such as:

- Cyclone identification (SID) and name
- Observation date and time
- Latitude and longitude
- Wind speed
- Atmospheric pressure
- Distance from land
- Storm movement information

The raw dataset is processed and filtered for regional cyclone analysis.

**Note:** The original raw dataset is not included in this GitHub repository. Users must obtain it separately from the official IBTrACS source.

## ⚙️ Project Workflow

### 1. Data Collection and Preprocessing
- Collected historical cyclone observations from IBTrACS.
- Identified relevant cyclone records for regional analysis.
- Cleaned and processed the dataset.
- Handled missing values and selected relevant variables.

### 2. Exploratory Data Analysis (EDA)
- Analyzed historical cyclone tracks.
- Studied wind-speed distributions.
- Examined atmospheric pressure patterns.
- Investigated the relationship between wind speed and pressure.
- Generated visualizations to understand cyclone behaviour.

### 3. Feature Engineering

Created 15 input features, including:

- Current wind speed
- Previous wind speed at 3-hour and 6-hour intervals
- Current atmospheric pressure
- Previous pressure at 3-hour and 6-hour intervals
- Wind-speed changes
- Latitude and longitude
- Distance from land
- Month-based cyclical features
- Hour-based cyclical features

### 4. Temporal Feature Validation

Historical cyclone observations contain irregular time intervals. Simple row-based lag generation can therefore select observations that do not correspond to the intended time intervals.

To address this issue:

- Replaced simple row-based lag generation with exact timestamp-based matching.
- Validated historical 3-hour and 6-hour wind and pressure features.
- Checked target alignment.
- Performed feature leakage checks.

The corrected temporal lag features passed the validation checks.

### 5. Target Creation

Created the target variable:

`target_wind_12h`

It represents cyclone wind speed 12 hours after the current observation.

### 6. Model Training

Evaluated three approaches:

- Random Forest Regressor
- XGBoost Regressor
- Persistence Baseline

The persistence baseline assumes that future wind speed remains equal to the current observed wind speed.

### 7. Model Evaluation

Used the following evaluation metrics:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

Models were evaluated using a cyclone-grouped train-test split to prevent observations from the same cyclone appearing in both training and testing sets.

## 🧠 Machine Learning Models

**Random Forest Regressor**

An ensemble learning algorithm that combines multiple decision trees to generate predictions.

**XGBoost Regressor**

A gradient boosting algorithm that builds decision trees sequentially to improve predictive performance.

**Persistence Baseline**

A reference approach that predicts future wind speed using the current observed wind speed.

## 📈 Final Model Performance

The following results were obtained after correcting temporal lag-feature generation and retraining the models.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | 6.6296 | 10.0968 | 0.8078 |
| XGBoost | **5.6768** | **8.4548** | **0.8652** |
| Persistence Baseline | 7.0468 | 12.7263 | 0.6947 |

*MAE and RMSE are measured in knots.*

### 🏆 Best Performing Model: XGBoost

XGBoost achieved the best performance among the evaluated approaches.

- **MAE:** 5.6768 knots
- **RMSE:** 8.4548 knots
- **R²:** 0.8652
- **MAE improvement over persistence:** 19.44%
- **RMSE improvement over persistence:** 33.56%

### Evaluation Setup

| Evaluation detail | Value |
|---|---:|
| Training observations | 2,740 |
| Testing observations | 555 |
| Training cyclones | 136 |
| Testing cyclones | 34 |
| Cyclone overlap | 0 |

The cyclone-grouped split ensured that the test cyclones were not included in the training dataset.

## 🔍 Feature Importance

The corrected XGBoost model identified the following influential features:

| Feature | Importance |
|---|---:|
| Current Wind Speed | 0.392603 |
| Previous Wind Speed (3h) | 0.267268 |
| Distance from Land | 0.094365 |
| Atmospheric Pressure | 0.061102 |
| Wind Change (6h) | 0.057070 |
| Previous Wind Speed (6h) | 0.029529 |

These values represent model feature importance scores. They indicate the model's reliance on individual features and do not establish causal relationships.

## 📉 Project Visualizations

### 1. Odisha Regional Cyclone Wind Map

Shows the geographical distribution of historical cyclone wind observations in the Odisha regional study area.

![Odisha Regional Wind Map](reports/eda/05_odisha_regional_wind_map.png)

### 2. Actual vs. Predicted Wind Speed

Compares actual cyclone wind speeds with predictions from the corrected XGBoost model.

![Actual vs Predicted Wind Speed](reports/model_evaluation/corrected_actual_vs_predicted.png)

### 3. Feature Importance Comparison

Highlights the relative importance of input features used by the evaluated models.

![Feature Importance Comparison](reports/model_evaluation/corrected_feature_importance_comparison.png)

### 4. Model Error Comparison

Compares the prediction errors of Random Forest, XGBoost, and the persistence baseline.

![Model Error Comparison](reports/model_evaluation/corrected_model_error_comparison.png)

### 5. Prediction Error Distribution

Visualizes the distribution of prediction errors from the corrected model evaluation.

![Prediction Error Distribution](reports/model_evaluation/corrected_prediction_error_distribution.png)

All visualizations are generated from the project's analysis and model evaluation outputs.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost |
| Model Management | Joblib |
| Development Environment | VS Code, Jupyter Notebook |
| Version Control | Git, GitHub |

## 📁 Project Structure

```text
Odisha_Cyclone_Intelligence/
│
├── dashboard/
│   └── .gitkeep
│
├── data/
│   └── processed/
│       └── odisha_ml_dataset.csv
│
├── models/
│   └── xgboost_cyclone_model_corrected.joblib
│
├── notebooks/
│   └── Day 1–9 analysis and modelling scripts
│
├── reports/
│   ├── eda/
│   └── model_evaluation/
│
├── src/
│   └── .gitkeep
│
├── .gitignore
├── README.md
└── requirements.txt
```

The raw dataset, virtual environment, intermediate datasets, and other excluded model artifacts are not included in the published repository.

## ⚠️ Limitations

- Historical cyclone datasets may contain missing meteorological observations.
- Prediction performance may vary across cyclone intensity categories.
- Extreme cyclone intensity changes can be difficult to predict.
- The model is trained on historical observations and is not a real-time forecasting system.
- The results are experimental and should not replace official meteorological forecasts or emergency warnings.

## 🚀 Future Improvements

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

## 📌 Disclaimer

This project is developed for academic, learning, and portfolio purposes. It is intended for historical cyclone analysis and experimental wind-speed prediction. It is not an official cyclone forecasting or early-warning system.

**Data Source:** [IBTrACS – NOAA National Centers for Environmental Information](https://www.ncei.noaa.gov/products/international-best-track-archive)