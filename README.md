# Loan Approval Prediction using K-Nearest Neighbors (KNN)

A machine learning project that predicts loan approval/rejection using the K-Nearest Neighbors classifier with comprehensive data preprocessing, exploratory data analysis, and model optimization.

## Project Overview

This project implements a KNN-based classification system to predict loan approval status based on applicant features. It includes:
- Exploratory Data Analysis (EDA) with visualizations
- Feature engineering and encoding
- Scaling experiments (StandardScaler vs MinMaxScaler)
- Hyperparameter tuning (K-value optimization)
- Model evaluation using multiple metrics

## Files

- `KNN_PROJECT.ipynb.py` — Main script with data loading, preprocessing, EDA, model training, k-tuning, and evaluation
- `app.py` — Flask web application for loan prediction using saved models
- `train_u6lujuX_CVtuZ9i.csv` — Dataset with loan application records
- `templates/index.html` — HTML template for the web interface
- `model.pkl` — Trained KNN model (generated after running the script)
- `scaler.pkl` — Fitted StandardScaler (generated after running the script)
- `columns.pkl` — Feature column names for alignment (generated after running the script)

## Dataset Features

- **ApplicantIncome** — Income of the applicant
- **LoanAmount** — Amount of loan requested
- **Loan_Term** — Term of the loan
- **Credit_History** — Credit history status
- **Gender** — Applicant gender
- **Married** — Marital status
- **Dependents** — Number of dependents
- **Education** — Education level (Graduate/Not Graduate)
- **Self_Employed** — Self-employment status
- **Property_Area** — Area type (Urban/Rural/Semiurban)
- **Loan_Status** — Target variable (Y/N)

## Requirements

Python 3.8+ and the following packages:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn flask
```

## Usage

### Running the Model Training Script

1. Ensure the dataset file `train_u6lujuX_CVtuZ9i.csv` is in the same directory as the script.

2. Run the training script:

```bash
python KNN_PROJECT.ipynb.py
```

The script will:
- Load and inspect the dataset
- Generate EDA visualizations (loan status ratio, income distribution, credit history influence)
- Handle missing values using mode imputation for categorical features and median for numerical features
- Encode categorical variables (ordinal, binary, and one-hot encoding)
- Compare scaling methods (No Scaling, StandardScaler, MinMaxScaler)
- Perform k-value tuning (k=1 to k=40) optimizing for recall on loan rejections
- Train the final KNN model
- Generate evaluation metrics and ROC curve
- Save trained model, scaler, and feature columns as pickle files

### Running the Flask Web Application

```bash
python app.py
```

The application will start on `http://localhost:5000` and allow you to input applicant details to get loan approval predictions.

## Model Features

### Preprocessing
- **Missing Value Imputation** — Mode for categorical, median for numerical
- **Feature Encoding** — Ordinal encoding for Education and Dependents, binary encoding for Gender/Married/Self_Employed, one-hot encoding for Property_Area
- **Feature Scaling** — StandardScaler applied (determined as optimal through experiments)

### Hyperparameter Tuning
- Tests k-values from 1 to 40
- Optimizes for maximizing recall on loan rejections (minimizes false negatives for risky loans)
- Selects best k based on risk minimization criteria

### Model Evaluation Metrics
- **Accuracy** — Overall correctness of predictions
- **Precision** — Accuracy of positive predictions
- **Recall (Approval)** — Coverage of actual approvals
- **Recall (Rejection)** — Coverage of actual rejections
- **F1-Score** — Harmonic mean of precision and recall
- **ROC-AUC** — Area under the ROC curve

## Key Visualizations

The script generates the following plots:
- `loan_status_ratio.png` — Distribution of loan approvals vs rejections
- `distributions.png` — Income and loan amount distributions
- `credit_history_influence.png` — Credit history impact on loan status
- `k_tuning.png` — Accuracy and recall metrics vs k-values
- `roc_curve.png` — ROC curve for model performance

## Results

The model identifies the optimal k-value through comprehensive tuning and provides detailed performance metrics including confusion matrix, classification report, and ROC curve analysis.

## Notes

- The dataset is split 80% training and 20% testing with stratification to maintain class balance
- StandardScaler was selected as the optimal scaling method based on experiments
- Model optimization prioritizes recall on loan rejections to minimize risk (false approvals)
- Pickle files (model.pkl, scaler.pkl, columns.pkl) are saved for deployment and inference

## License

This repository contains example code. Add a license if you plan to publish or redistribute.
