# Bank Customer Churn Prediction

A machine learning project that predicts customer attrition (churn) for a bank using demographic and transaction data. Four classification models — K-Nearest Neighbors, Logistic Regression, Decision Tree, and Random Forest — are trained and compared to identify which customers are likely to close their credit card account.

## Overview

Customer churn is costly for banks, and being able to flag at-risk customers early lets them intervene with retention offers. This project uses the **BankChurners** dataset to build and evaluate several classifiers that predict whether a customer is an *Existing Customer* or an *Attrited Customer*.

## Dataset

- **Source:** [BankChurners.csv on Kaggle](https://www.kaggle.com/datasets/imanemag/bankchurnerscsv)
- **File:** `BankChurners.csv`
- **Rows:** 10,127 customers
- **Target variable:** `Attrition_Flag` (`Existing Customer` / `Attrited Customer`)
- **Features include:**
  - Demographics: `Customer_Age`, `Gender`, `Dependent_count`, `Education_Level`, `Marital_Status`, `Income_Category`
  - Account info: `Card_Category`, `Months_on_book`, `Total_Relationship_Count`, `Months_Inactive_12_mon`, `Contacts_Count_12_mon`
  - Financial activity: `Credit_Limit`, `Total_Revolving_Bal`, `Avg_Open_To_Buy`, `Total_Amt_Chng_Q4_Q1`, `Total_Trans_Amt`, `Total_Trans_Ct`, `Total_Ct_Chng_Q4_Q1`, `Avg_Utilization_Ratio`

> Note: The dataset has a class imbalance — roughly 84% Existing Customers vs. 16% Attrited Customers.

## Workflow

1. **Data loading & cleaning** — load the CSV, drop the unused `Unnamed: 21` column.
2. **Feature scaling** — numeric features standardized with `StandardScaler`.
3. **Train/test split** — 70/30 split (`random_state=42`).
4. **Model training** — four classifiers trained on the scaled features:
   - K-Nearest Neighbors (KNN), including a sweep over `k = 1–54` to find the optimal number of neighbors
   - Logistic Regression
   - Decision Tree (Gini criterion, with tree visualizations)
   - Random Forest (31 estimators)
5. **Evaluation** — each model assessed with confusion matrix, classification report (precision/recall/F1), and accuracy score.

## Tech Stack

- Python
- pandas, numpy — data handling
- matplotlib — visualization (accuracy-vs-k plot, decision tree plots)
- scikit-learn — preprocessing, model training, and evaluation

## Results

| Model | Accuracy |
|---|---|
| K-Nearest Neighbors (k=51) | 89.67% |
| Logistic Regression | 89.87% |
| Decision Tree | 92.89% |
| **Random Forest (n=31)** | **95.56%** |

Random Forest gave the best overall accuracy and the most balanced precision/recall across both classes.

## Project Structure

```
.
├── Dishant_kharkwal_6weeks_FinalProject.ipynb   # Main analysis notebook
├── BankChurners.csv                        # Dataset (not included — see below)
└── README.md
```

## Getting Started

### Prerequisites

```bash
pip install pandas numpy matplotlib scikit-learn
```

### Running the notebook

1. Download `BankChurners.csv` from [Kaggle](https://www.kaggle.com/datasets/imanemag/bankchurnerscsv), place it in the project directory, and update the file path in the notebook to point to it.
2. Launch Jupyter and run the notebook top to bottom:

```bash
jupyter notebook Dishant_kharkwal_6weeks_FinalProject.ipynb
```

## Possible Improvements

- Encode categorical features (`Gender`, `Education_Level`, `Marital_Status`, `Income_Category`, `Card_Category`) instead of leaving them unscaled/unused in the model input.
- Address class imbalance (e.g., SMOTE, class weighting) to improve recall on the minority "Attrited Customer" class.
- Hyperparameter tuning (GridSearchCV) for KNN, Decision Tree, and Random Forest.
- Feature importance analysis to identify the strongest churn predictors.
