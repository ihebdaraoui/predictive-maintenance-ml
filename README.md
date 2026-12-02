# Predictive Maintenance with Machine Learning

Binary classification of industrial equipment failures from sensor and operational data. Failures are rare in this data, so the project focuses on handling class imbalance and keeping the number of missed failures as low as possible.

## Context

Unplanned equipment failures cause downtime and costly repairs. The goal is to flag units that are likely to fail so that maintenance can be scheduled beforehand. Since a missed failure costs far more than a false alarm, recall on the failure class is the main metric, with precision monitored alongside it.

## Data

The project uses five tabular files containing sensor readings and operational indicators. The files are stored on Google Drive and loaded directly in the Colab notebook. They are not included in this repository.

Preprocessing steps:

- Cleaning and aligning the features across the five sources
- Scaling numerical features with `StandardScaler`
- Handling class imbalance with SMOTE (Logistic Regression and Random Forest) and class weighting (XGBoost)

## Models

Three classifiers were trained and compared:

1. Logistic Regression with SMOTE
2. Random Forest with SMOTE
3. XGBoost with class weighting

Each model is evaluated with a confusion matrix and a classification report. A comparison table summarizes the results.

## Results

| Model | Precision | Recall | F1-score | Missed failures (FN) | False alarms (FP) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (SMOTE) | 0.45 | 1.00 | 0.62 | 3 | 5,717 |
| Random Forest (SMOTE) | 0.98 | 0.99 | 0.99 | 26 | 97 |
| XGBoost (class weighting) | 0.98 | 1.00 | 0.99 | 9 | 111 |

Logistic Regression catches almost every failure but raises over 5,700 false alarms, which makes it impractical. Random Forest produces few false alarms but misses 26 failures. XGBoost gives the best compromise (9 missed failures, 111 false alarms) and was selected as the final model.

## Feature importance

Feature importance was computed from the tree-based models to identify which sensor and operational variables contribute most to the predictions. The plot is available in the notebook.

## Repository structure

```text
predictive-maintenance-ml/
├── predictive_maintenance_xgboost.ipynb   # Data preparation, training and evaluation (Google Colab)
├── maintenance_model_xgboost.pkl          # Trained XGBoost model (saved with joblib)
├── model_columns.pkl                      # Feature names expected by the model
└── README.md
```

## Usage

Install the dependencies:

```bash
pip install pandas numpy scikit-learn imbalanced-learn xgboost joblib
```

Load the model and predict on new data:

```python
import joblib
import pandas as pd

model = joblib.load("maintenance_model_xgboost.pkl")
columns = joblib.load("model_columns.pkl")

new_data = pd.read_csv("new_data.csv")[columns]
predictions = model.predict(new_data)
```

New data must be preprocessed in the same way as in the notebook before calling `predict`.

## Limitations

- Results come from a single train/test split and may vary with another split.
- SMOTE is applied to the training set only, to avoid data leakage.
- The model has not been tested on equipment or sites other than those in the dataset.
