# AirFix — Intelligent Air Quality Data Diagnostics and Recovery System

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)

## Overview

AirFix is a machine learning-based data quality management system designed to improve the completeness of air quality monitoring data. It implements an automated, attribute-specific recovery framework that trains 45 regression models and selects the best 15 for missing value recovery. An interactive Google Colab interface supports CSV uploads and manual data entry.

## Problem Statement

Sensor malfunctions, communication failures and environmental interference can result in incomplete air quality datasets, affecting environmental analysis and downstream predictive models. Conventional statistical imputation may fail to capture relationships between environmental conditions, pollutant concentrations and sensor responses. AirFix addresses this problem using attribute-specific regression models.

## Key Features

- Automated training and comparison of 45 regression models across 15 target attributes.
- Independent model selection and recovery for each attribute.
- Support for multiple missing measurements within a record.
- Chronological training, validation and testing.
- Preservation of existing measurements.
- Interactive CSV upload, manual entry, recovery statistics and CSV export.

## Dataset

| Parameter | Description |
|---|---|
| File | `AirFix_Benchmark_Data.csv` |
| Type | Synthetic |
| Records | 26,280 |
| Attributes | 17 |
| Measurement attributes | 15 |
| Stations | S1, S2, S3 |
| Frequency | Hourly |
| Period | January–December 2025 |
| Missing measurements | 19,497 |
| Missing percentage per measurement attribute | 4.65%–5.19% |

### Data Dictionary

| Attribute | Description |
|---|---|
| Timestamp | Measurement date and time |
| Station | Monitoring station identifier |
| T | Ambient temperature |
| RH | Relative humidity |
| AH | Absolute humidity |
| CO(GT) | Reference carbon monoxide concentration |
| Sensor_CO | Carbon monoxide sensor response |
| NMHC(GT) | Reference non-methane hydrocarbon concentration |
| Sensor_NMHC | Non-methane hydrocarbon sensor response |
| C6H6(GT) | Reference benzene concentration |
| Sensor_C6H6 | Benzene sensor response |
| NOx(GT) | Reference nitrogen oxides concentration |
| Sensor_NOx | Nitrogen oxides sensor response |
| NO2(GT) | Reference nitrogen dioxide concentration |
| Sensor_NO2 | Nitrogen dioxide sensor response |
| O3(GT) | Reference ozone concentration |
| Sensor_O3 | Ozone sensor response |

## System Architecture

```mermaid
flowchart TD
    A[Air Quality Dataset] --> B[Preprocessing and EDA]
    B --> C[Feature Engineering]
    C --> D[Chronological Data Splitting]
    D --> E[Attribute-Specific Data Preparation]
    E --> F[Linear Regression]
    E --> G[Decision Tree]
    E --> H[Random Forest]
    F --> I[45 Trained Models]
    G --> I
    H --> I
    I --> J[Validation and Model Selection]
    J --> K[15 Selected Models]
    K --> L[Testing]
    L --> M[Recovery Engine]
    M --> N[Interactive Interface]
    N --> O[Recovered Dataset]
```

## Methodology

1. **Preprocessing and EDA:** Check duplicates, timestamp continuity, missing values and correlations. Corresponding sensor-reference correlations range from 0.80 to 0.87.
2. **Feature engineering:** Extract Hour, Month and DayOfWeek; one-hot encode station identifiers.
3. **Chronological splitting:** Divide records into training (70%, 18,396), validation (15%, 3,942) and testing (15%, 3,942).
4. **Data preparation:** Treat each measurement as an independent target. Exclude missing targets from supervised training and fit median imputation on training predictors only. Standardize inputs for Linear Regression.
5. **Model training:** Train Linear Regression, Decision Tree Regressor and Random Forest Regressor for each of the 15 targets using a reusable pipeline.
6. **Evaluation:** Calculate MAE, MSE, RMSE and R². Select the highest validation R² model for each attribute and evaluate it on the held-out test period.
7. **Recovery:** Predict missing entries independently from the original inputs, preserving existing measurements and preventing earlier predictions from influencing subsequent predictions.

## Results

| Algorithm | Average validation R² | Selected attributes |
|---|---:|---:|
| Linear Regression | 0.7710 | 13 |
| Decision Tree | 0.6928 | 0 |
| Random Forest | 0.7716 | 2 |

Random Forest achieved a slightly higher average validation R², while Linear Regression performed best for 13 individual attributes.

### Attribute-Specific Performance

| Attribute | Selected model | Validation R² | Test R² |
|---|---|---:|---:|
| T | Linear Regression | 0.7549 | 0.7457 |
| RH | Linear Regression | 0.7340 | 0.7191 |
| AH | Linear Regression | 0.7349 | 0.7127 |
| CO(GT) | Linear Regression | 0.8583 | 0.8507 |
| Sensor_CO | Linear Regression | 0.8082 | 0.7982 |
| NMHC(GT) | Linear Regression | 0.8663 | 0.8611 |
| Sensor_NMHC | Linear Regression | 0.8213 | 0.8129 |
| C6H6(GT) | Linear Regression | 0.7685 | 0.7783 |
| Sensor_C6H6 | Linear Regression | 0.7262 | 0.7291 |
| NOx(GT) | Random Forest | 0.8422 | 0.8391 |
| Sensor_NOx | Random Forest | 0.7867 | 0.7840 |
| NO2(GT) | Linear Regression | 0.8031 | 0.7976 |
| Sensor_NO2 | Linear Regression | 0.7314 | 0.7435 |
| O3(GT) | Linear Regression | 0.7335 | 0.7373 |
| Sensor_O3 | Linear Regression | 0.6939 | 0.6924 |

### Recovery Performance

| Metric | Result |
|---|---:|
| Missing values before recovery | 19,497 |
| Recovered measurements | 19,497 |
| Remaining missing values | 0 |
| Recovery coverage | 100% |
| Highest test R² | 0.8611 |

**100% recovery coverage means all missing entries were populated, not that predictions are 100% accurate.**

## Interactive User Interface

- **CSV upload:** Validate and preview a dataset, recover missing values, view recovery statistics and download the processed CSV.
- **Manual entry:** Enter timestamp, station and available measurements; leave missing fields blank and view predictions alongside the selected models.

## Technology Stack

Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, IPyWidgets and Google Colab.

## Getting Started

1. Open `AirFix_recovery_system.ipynb` in Google Colab.
2. Upload `AirFix_Benchmark_Data.csv` to the root of Google Drive.
3. Mount Google Drive when prompted.
4. Execute the notebook cells sequentially to train and evaluate models.
5. Use the interactive interface at the end of the notebook.

The input schema requires Timestamp (DD-MM-YYYY HH:MM), Station (S1, S2 or S3), and all 15 measurement columns. Missing measurements may be left blank.

## Limitations

- The synthetic dataset does not fully represent real-world sensor behaviour.
- Recovery reliability depends on available predictor measurements.
- The interface supports the predefined schema and station identifiers.
- Test metrics use observed target values; the original ground truth of missing entries is not evaluated.
- Anomaly detection is not implemented in the current version.

## Future Scope

- Anomaly detection for spikes, stuck readings and inconsistent measurement patterns.
- Real-world dataset validation and sensor drift analysis.
- Uncertainty estimation for recovered measurements.
- Hyperparameter optimization.
- Standalone web application and real-time IoT integration.
- Expansion to additional sensors, pollutants and monitoring stations.

## Conclusion

AirFix provides a modular foundation for intelligent environmental data quality management by automating independent model training, selection and missing measurement recovery.

---
**AirFix — Recovering missing data. Restoring data completeness.**
