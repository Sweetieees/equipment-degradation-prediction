# Predictive Maintenance Using Multivariate Sensor Data
## Overview

This project develops a machine learning pipeline to predict equipment degradation and identify near-failure conditions using multivariate sensor data. The objective is to support predictive maintenance strategies, enabling early detection of potential failures and reducing unplanned downtime.

The project is inspired by real-world industrial applications where data-driven models are used to monitor system health and improve operational efficiency.

## Objectives
- Analyze multivariate time-series sensor data from industrial systems
- Engineer features that capture degradation patterns over time
- Build machine learning models to detect near-failure conditions
- Evaluate model performance using appropriate metrics
- Derive insights relevant to real-world maintenance and operations

## Dataset
- Source: NASA C-MAPSS Turbofan Engine Dataset
- Description: Simulated run-to-failure data for multiple engines
- Features include:
    - Engine ID (unit_number)
    - Time cycles (time_in_cycles)
    - Operational settings
    - 21 sensor measurements

## Methodology

1. Data Preprocessing
- Assigned column names to raw dataset
- Computed Remaining Useful Life (RUL) for each engine
- Created binary classification target:
    - failure_soon = 1 if RUL ≤ 30 cycles
    - failure_soon = 0 otherwise

2. Feature Engineering
To better capture system degradation, the following features were created:

- Rolling statistics
   - Rolling mean (window = 5)
   - Rolling standard deviation
- Lag features
   - Previous cycle sensor values

3. Model Development
- Model used: Random Forest Classifier
- Additional handling:
   - Missing values handled via imputation
   - Class imbalance addressed using class_weight="balanced"
   - Data split performed using GroupShuffleSplit based on engine ID to prevent data leakage

4. Evaluation Metrics
- ROC-AUC
- Confusion Matrix
- Classification Report (Precision, Recall, F1-score)

## Results
- ROC-AUC: ~0.99
- Strong failure detection capability with low false negatives

- Confusion Matrix:
   [[3313  137]
    [  39  581]]
Interpretation:
- Most failure cases were correctly identified
- Very few failures were missed (low false negatives)
- Some false alarms exist but are acceptable in industrial contexts

## Key Insights

- Rolling statistical features were the most important predictors, indicating that degradation is better captured through trends over time
- Certain sensors (e.g., sensor_4, sensor_3, sensor_2) showed strong influence on failure prediction
- Temporal patterns are more informative than instantaneous sensor readings
- Proper data splitting (by engine ID) is critical to ensure realistic model evaluation

## Industrial Relevance

This project reflects how data science can be applied in real-world engineering systems:

- Enables early detection of equipment degradation
- Supports proactive maintenance scheduling
- Helps reduce unexpected downtime and operational costs
- Demonstrates how machine learning can assist in machinery diagnostics and prognostics

## Project Structure
predictive-maintenance/
│── data/
│── notebooks/
│── src/
│── results/
│── app/
│── README.md
│── main.py

## Future Improvements
- Implement XGBoost for performance comparison
- Use SHAP values for deeper model interpretability
- Extend to Remaining Useful Life (RUL) regression
- Deploy model using Streamlit dashboard for real-time monitoring

## Key Takeaways

- Temporal feature engineering significantly improves predictive performance
- Preventing data leakage is essential for reliable evaluation
- Machine learning models must be aligned with operational priorities (e.g., minimizing missed failures)
- Data science plays a critical role in modern industrial systems and predictive maintenance

## Author

Gifty Naa Teki Akuetteh
Master’s Student in Big Data
Junia ISEN, France