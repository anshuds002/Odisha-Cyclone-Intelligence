
# Odisha Cyclone Intelligence
## Exploratory Data Analysis (EDA) Report

### 1. Cyclone Frequency Analysis

The historical cyclone frequency analysis indicates considerable year-to-year variation in cyclone activity within the selected Odisha screening region. Several periods show relatively high cyclone frequency, while other periods record fewer cyclone occurrences. This variation highlights the importance of analysing historical cyclone patterns to understand regional cyclone activity and support disaster-risk assessment.

### 2. Wind Speed Distribution

The wind-speed distribution indicates that most recorded cyclone observations are concentrated around 25–30 knots. The distribution is positively skewed, with fewer observations at higher wind speeds. A small number of observations reach significantly higher intensity levels. This demonstrates the variation in cyclone intensity within the selected Odisha screening region and highlights the importance of analysing extreme wind-speed events.

### 3. Strongest Cyclones

The analysis of maximum recorded wind speeds identifies several high-intensity cyclones within the selected Odisha screening region. The 1999 unnamed cyclone recorded the highest value in the chart, followed by Amphan (2020). Other notable cyclones include Phailin (2013), Fani (2019), and Hudhud (2014). These observations demonstrate the presence of extreme wind-speed events in the historical dataset and highlight the importance of cyclone intensity analysis for regional disaster-risk assessment.

### 4. Atmospheric Pressure Distribution

The atmospheric pressure distribution indicates that most recorded observations fall within the range of approximately 990–1000 hPa. A smaller proportion of observations show considerably lower pressure values. These low-pressure observations are particularly relevant to cyclone intensity analysis because stronger tropical cyclones are generally associated with lower central atmospheric pressure. This variable can therefore provide useful information for the cyclone intensity prediction model.

### 5. Geographical Distribution

The geographical distribution analysis illustrates the spatial spread of recorded cyclone wind observations within the selected Odisha screening region. The observations are distributed across different latitude and longitude coordinates, with varying wind intensities. Most recorded observations represent comparatively lower wind speeds, while a smaller number indicate higher-intensity conditions. This spatial analysis provides a foundation for future cyclone-track visualization and district-level risk assessment.

### 6. Wind Speed vs Atmospheric Pressure Analysis

The relationship between wind speed and atmospheric pressure was investigated using 2,055 paired observations from 167 unique cyclones.

The Pearson correlation coefficient was -0.8749, indicating a strong negative linear association. The Spearman correlation coefficient was -0.471, indicating a moderate negative rank association.

These results suggest that lower atmospheric pressure tends to be associated with higher cyclone wind speeds in the selected dataset. The difference between the two correlation measures indicates that further investigation of nonlinear patterns and individual cyclone behaviour is necessary.

This analysis supports the inclusion of atmospheric pressure as a potential predictor in the experimental cyclone intensity prediction model.

Interpretation:
[Write the interpretation after reviewing the scatter plot
and correlation results.]

### 7. Cyclone-Wise Wind Speed and Pressure Correlation

A cyclone-wise correlation analysis was performed to understand the relationship between wind speed and atmospheric pressure for individual cyclones.

A total of 112 cyclones were analysed, considering only cyclones with at least five paired wind and pressure observations.

The mean Pearson correlation coefficient was -0.7722, while the median was -0.9241. These results indicate that most analysed cyclones exhibited a strong negative relationship between wind speed and atmospheric pressure.

However, a few cyclones showed positive correlations, demonstrating that individual storm behaviour can vary. Some correlation values were calculated from relatively small samples and should therefore be interpreted cautiously.

This analysis highlights atmospheric pressure as a potentially useful feature for the experimental cyclone intensity prediction model. Further validation will be required before using it for prediction.

### Data Limitation
The geographic screening rectangle is not an official
Odisha landfall boundary. Wind and pressure observations
are incomplete, and the analysis is based on available
New Delhi agency measurements.
