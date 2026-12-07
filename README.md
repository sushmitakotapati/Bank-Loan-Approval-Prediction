# Bank Loan Approval Prediction

## Project Overview
This project predicts whether a loan application will be approved or rejected using Machine Learning classification algorithms.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- Joblib
- Random Forest Classifier
- Support Vector Machine (SVM)
- GridSearchCV

## Dataset
The project uses the Loan Prediction dataset containing 614 records and 13 columns.

Target variable: `Loan_Status`

- Y = Loan Approved
- N = Loan Rejected

## Project Workflow
1. Load the dataset.
2. Handle missing values using SimpleImputer.
3. Convert categorical variables into numerical values.
4. Split the dataset into training and testing sets.
5. Train a Random Forest classification model.
6. Evaluate the model using accuracy, classification report, and confusion matrix.
7. Perform 5-fold cross-validation.
8. Tune an SVM model using GridSearchCV.
9. Save and load the trained model using Joblib.
10. Predict a new loan application.

## Model Results

| Model | Accuracy |
|---|---:|
| Random Forest | 83.74% |
| SVM | 82.93% |
| Random Forest Cross-Validation | 78.67% |
| SVM GridSearchCV Best CV Score | 75.97% |

## Best SVM Parameters
- C: 1
- Kernel: Linear
- Gamma: Scale

## Project Files
- `main.py` – Main Python program
- `train_u6lujuX_CVtuZ9i.csv` – Dataset
- `bank_loan_model.pkl` – Saved SVM model

## Conclusion
This project demonstrates how Machine Learning classification algorithms can be used to predict loan approval status. Random Forest achieved 83.74% test accuracy, while SVM achieved 82.93%.

## Author
AI & ML Student
