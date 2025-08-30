# Predicting Hospital Readmission for Diabetic Patients

## Project Overview

Hospital readmissions are a key metric for evaluating patient care and hospital quality. Reducing readmission rates improves patient outcomes and decreases healthcare costs. In this project, we aim to identify diabetic patients at high risk of readmission and predict readmission using machine learning techniques.

We sought to answer the following questions:

1. Which machine learning models can most accurately predict hospital readmissions for diabetic patients?  
2. What patient factors contribute most to the likelihood of readmission?  

## Data Description

The dataset contains medical and demographic records for diabetic patients, including numerical and categorical features such as:

- `time_in_hospital`  
- Number of inpatient visits  
- Number of diagnoses  
- Lab results and medication history  
- Demographics (age, gender, etc.)  

The dataset is highly imbalanced, with significantly more patients not readmitted than readmitted. To address this, we applied **SMOTE (Synthetic Minority Oversampling Technique)** to the training data before model training.

## Methodology

We implemented and compared four machine learning models:

1. **Logistic Regression**  
2. **Decision Tree**  
3. **Random Forest**  
4. **XGBoost**

### Key Steps

1. Load and preprocess the data.  
2. Apply **SMOTE** to the training set to handle class imbalance.  
3. Split the dataset into training and test sets (20% test size).  
4. Train each model on the resampled training data.  
5. Evaluate models on the original test set using the following metrics:  
   - Accuracy  
   - Precision  
   - Recall  
   - AUC (Area Under the ROC Curve)  

Hyperparameter tuning (e.g., `max_depth`, `min_samples_split`) was performed using **GridSearchCV** for tree-based models to optimize performance.

## Results

| Model | Accuracy | Precision | Recall | AUC |
|-------|---------|----------|--------|-----|
| **XGBoost (with SMOTE)** | 0.93 | 0.97 | 0.88 | 0.97 |
| **Random Forest (with SMOTE before split)** | 0.93 | 0.96 | 0.88 | 0.97 |
| **Decision Tree (with SMOTE)** | 0.86 | 0.88 | 0.83 | 0.92 |
| **Logistic Regression (with SMOTE)** | 0.89 | 0.94 | 0.84 | 0.94 |

### Observations

- **XGBoost** and **Random Forest** performed the best, achieving 0.93 accuracy and 0.97 AUC.  
- Decision Tree performed reasonably well but had slightly lower performance metrics.  
- Logistic Regression performed well on precision (0.94) but had lower recall compared to ensemble methods.  

Ensemble tree-based methods combined with oversampling are most effective for predicting hospital readmission in diabetic patients.

## Insights

- Patients with longer hospital stays (`time_in_hospital`) and multiple previous admissions are at higher risk of readmission.  
- The number of diagnoses correlates with readmission, reflecting disease complexity.  
- Applying **SMOTE before splitting** significantly improved model performance for imbalanced data.  

## Conclusion

This analysis demonstrates that machine learning can effectively predict hospital readmission for diabetic patients. Ensemble methods like **Random Forest** and **XGBoost**, when combined with oversampling techniques, provide robust predictions.

Hospitals can use such predictive models to identify high-risk patients and implement targeted interventions to reduce readmission rates, improving patient care and reducing healthcare costs.
