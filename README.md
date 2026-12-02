# AirFix — Intelligent Air Quality Data Diagnostics and Recovery System

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=flat&logo=scikitlearn&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?style=flat&logo=googlecolab&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Regression-blue)
![Status](https://img.shields.io/badge/Status-Active%20Development-success)

## Overview

**AirFix** is a machine learning-based data quality management system designed to improve the completeness and reliability of air quality monitoring data.

Instead of relying on conventional statistical imputation or a single predictive model, AirFix implements an automated, attribute-specific recovery framework that identifies the most suitable regression model for each measurement attribute.

The system also provides an interactive interface for recovering missing measurements through CSV uploads and manual data entry.

## Problem Statement

Air quality monitoring systems continuously generate environmental and pollutant measurements. However, sensor malfunctions, communication failures and environmental interference can result in incomplete datasets.

Missing measurements can negatively affect:

- Environmental analysis and research.
- Air quality monitoring and forecasting.
- Reliability of downstream machine learning models.
- Data-driven environmental decision-making.

Traditional imputation techniques may fail to capture complex relationships between environmental parameters, pollutant concentrations and sensor responses.

AirFix addresses this problem through machine learning-based missing value recovery.

## Key Features

- Automated training of 45 regression models.
- Independent recovery models for 15 measurement attributes.
- Attribute-specific model selection.
- Support for multiple missing measurements within a record.
- Chronological training, validation and testing.
- Preservation of existing measurements.
- Interactive CSV upload and manual entry interface.
- Recovery statistics and downloadable processed datasets.

## Dataset

The project uses a synthetically generated air quality dataset designed to simulate hourly measurements across three monitoring stations.

| Parameter | Description |
|---|---|
| Dataset | AirFix_Benchmark_Data.csv |
| Dataset Type | Synthetic |
| Total Records | 26,280 |
| Total Attributes | 17 |
| Measurement Attributes | 15 |
| Monitoring Stations | 3 — S1, S2 and S3 |
| Measurement Frequency | Hourly |
| Time Period | January–December 2025 |
| Missing Measurements | 19,497 |
| Missing Percentage per Measurement Attribute | 4.65%–5.19% |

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
graph TD
    A["Air Quality Dataset"] --> B["Data Preprocessing"]
    B --> C["Exploratory Data Analysis"]
    C --> D["Feature Engineering"]
    D --> E["Chronological Data Splitting"]
    E --> F["Attribute-Specific Data Preparation"]
    F --> G["Linear Regression"]
    F --> H["Decision Tree"]
    F --> I["Random Forest"]
    G --> J["45 Trained Models"]
    H --> J
    I --> J
    J --> K["Model Evaluation and Comparison"]
    K --> L["15 Best Performing Models"]
    L --> M["Testing"]
    M --> N["Missing Value Recovery Engine"]
    N --> O["Interactive User Interface"]
    O --> P["Recovered Dataset"]
```

## Methodology

### 1. Data Preprocessing and EDA

- Dataset structure and numerical distributions.
- Duplicate record detection.
- Timestamp conversion and chronological sorting.
- Hourly continuity verification.
- Missing value analysis.
- Feature correlation analysis.

The exploratory analysis identified strong positive correlations between corresponding reference pollutant measurements and sensor responses, ranging from 0.80 to 0.87.

### 2. Feature Engineering

Temporal features are extracted from the timestamp:

- Hour
- Month
- DayOfWeek

Station identifiers are converted into numerical features using one-hot encoding.

### 3. Data Splitting

The dataset is divided chronologically to reduce the risk of temporal data leakage.

| Dataset | Proportion | Records |
|---|---:|---:|
| Training | 70% | 18,396 |
| Validation | 15% | 3,942 |
| Testing | 15% | 3,942 |

### 4. Attribute-Specific Model Training

Each of the 15 measurement attributes is independently treated as a target variable, while the remaining relevant attributes are used as predictors.

Three regression algorithms are trained for every target attribute:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

**Total models trained = 15 attributes × 3 algorithms = 45 models**

A reusable training pipeline automates data preparation, model training, evaluation and storage.

Records with missing target values are excluded from supervised training. Missing predictor values are handled using median imputation fitted exclusively on training data. Standardization is applied to Linear Regression.

### 5. Model Evaluation and Selection

Models are evaluated using:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- Coefficient of Determination (R²)

The model with the highest validation R² score is selected independently for each target attribute.

This approach enables AirFix to use different regression algorithms depending on the relationships associated with individual measurements.

### 6. Missing Value Recovery

The 15 selected models are integrated into a unified recovery engine.

The recovery engine:

- Identifies missing measurements.
- Applies the corresponding preprocessing pipeline.
- Generates predictions using the selected model.
- Replaces only missing values.
- Preserves existing measurements.

Each attribute is recovered independently using the original input data to prevent previously predicted values from influencing subsequent predictions.

## Results

### Overall Model Performance

| Algorithm | Average Validation R² | Selected Attributes |
|---|---:|---:|
| Linear Regression | 0.7710 | 13 |
| Decision Tree | 0.6928 | 0 |
| Random Forest | 0.7716 | 2 |

Although Random Forest achieved a slightly higher average validation R², Linear Regression performed better for most individual attributes.

### Attribute-Specific Performance

| Attribute | Selected Model | Validation R² | Test R² |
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
| Missing Values Before Recovery | 19,497 |
| Recovered Measurements | 19,497 |
| Remaining Missing Values | 0 |
| Recovery Coverage | 100% |
| Highest Test R² | 0.8611 |

All missing measurements were successfully populated with model-generated predictions.

**Note:** 100% recovery coverage indicates that all missing entries were filled. It does not imply 100% prediction accuracy.

## Interactive User Interface

AirFix incorporates an interactive interface developed using IPyWidgets within Google Colab.

### CSV Upload Mode

- Upload an air quality dataset.
- Validate the dataset structure.
- Preview uploaded measurements.
- Recover missing values.
- View attribute-wise recovery statistics.
- Download the recovered dataset.

### Manual Entry Mode

- Enter timestamp and station details.
- Enter available measurement values.
- Leave missing measurements blank.
- Recover one or multiple missing attributes.
- View predicted measurements and the corresponding models.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical computations |
| Scikit-learn | Model training and evaluation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| IPyWidgets | Interactive user interface |
| Google Colab | Development and execution environment |

## Getting Started

### Prerequisites

- Google Colab
- Google Drive
- AirFix_Benchmark_Data.csv

### Execution

1. Download `AirFix_recovery_system.ipynb` from this repository.
2. Open the notebook in Google Colab.
3. Upload `AirFix_Benchmark_Data.csv` to the root directory of Google Drive.
4. Mount Google Drive when prompted.
5. Execute all notebook cells sequentially.
6. Navigate to the interactive interface at the end of the notebook.
7. Choose CSV upload or manual entry to recover missing measurements.

## Limitations

- The current dataset is synthetic and does not fully represent real-world sensor behaviour.
- Recovery reliability depends on the availability and quality of predictor measurements.
- The current implementation supports the predefined dataset schema and station identifiers.
- Test metrics are calculated using available target measurements, not the original ground-truth values of missing entries.
- Anomaly detection is not implemented in the current version.

## Future Scope

- **Anomaly Detection:** Identify abnormal spikes, stuck sensor readings and inconsistent measurement patterns.
- **Real-World Validation:** Evaluate recovery performance using actual air quality monitoring datasets.
- **Sensor Drift Analysis:** Identify gradual deviations in sensor behaviour.
- **Uncertainty Estimation:** Provide confidence estimates for recovered measurements.
- **Model Optimization:** Improve predictive performance through hyperparameter tuning.
- **Standalone Application:** Deploy AirFix as an independent web-based platform.
- **Real-Time Integration:** Extend the system to support continuous IoT sensor data streams.
- **Scalable Architecture:** Expand the recovery framework to additional sensors, pollutants and monitoring stations.

## Conclusion

AirFix demonstrates how an automated, attribute-specific machine learning framework can improve data completeness without relying on a single regression algorithm.

By training, evaluating and selecting models independently for each measurement attribute, the system provides a modular foundation for intelligent environmental data quality management.

---

**AirFix — Recovering missing data. Restoring data completeness.**
