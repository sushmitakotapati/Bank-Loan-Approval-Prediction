
# BANK LOAN APPROVAL PREDICTION
# SkillNexis - Week 4

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report, confusion_matrix


# 1. Load Dataset
df = pd.read_csv("train_u6lujuX_CVtuZ9i.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# 2. Data Preprocessing
df = df.drop("Loan_ID", axis=1)

X = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"].map({"Y": 1, "N": 0})

numerical_cols = X.select_dtypes(include=["number"]).columns
categorical_cols = X.select_dtypes(
    include=["object", "str", "category"]
).columns

num_imputer = SimpleImputer(strategy="median")
X[numerical_cols] = num_imputer.fit_transform(X[numerical_cols])

cat_imputer = SimpleImputer(strategy="most_frequent")
X[categorical_cols] = cat_imputer.fit_transform(X[categorical_cols])

X = pd.get_dummies(X, drop_first=True, dtype=int)

print("\nData preprocessing completed!")


# 3. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)
print("Remaining missing values:", X.isnull().sum().sum())


# 4. Random Forest Model
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

print("\nRandom Forest Model Evaluation")
print("Accuracy:", accuracy_score(y_test, rf_predictions) * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, rf_predictions))

print("Confusion Matrix:")
print(confusion_matrix(y_test, rf_predictions))


# 5. Cross Validation
cv_scores = cross_val_score(
    rf_model,
    X,
    y,
    cv=5,
    scoring="accuracy"
)

print("\nCross Validation Scores:")
print(cv_scores)

print("Mean Cross Validation Accuracy:")
print(cv_scores.mean() * 100, "%")


# 6. SVM with Fast GridSearchCV
svm_model = SVC()

param_grid = {
    "C": [1],
    "kernel": ["linear", "rbf"],
    "gamma": ["scale"]
}

grid_search = GridSearchCV(
    estimator=svm_model,
    param_grid=param_grid,
    cv=2,
    scoring="accuracy",
    n_jobs=1,
    verbose=2
)

print("\nStarting SVM GridSearchCV...")

grid_search.fit(X_train, y_train)

print("\nSVM GridSearchCV Results")
print("Best Parameters:", grid_search.best_params_)
print("Best Cross Validation Score:", grid_search.best_score_ * 100, "%")


# 7. Evaluate Best SVM Model
best_svm_model = grid_search.best_estimator_

svm_predictions = best_svm_model.predict(X_test)

print("\nSVM Model Evaluation")
print("Accuracy:", accuracy_score(y_test, svm_predictions) * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, svm_predictions))

print("Confusion Matrix:")
print(confusion_matrix(y_test, svm_predictions))


# 8. Save Model
joblib.dump(best_svm_model, "bank_loan_model.pkl")

print("\nModel saved successfully!")


# 9. Load Saved Model
loaded_model = joblib.load("bank_loan_model.pkl")

print("Saved model loaded successfully!")


# 10. Predict New Data
new_data = X_test.iloc[[0]]

new_prediction = loaded_model.predict(new_data)

if new_prediction[0] == 1:
    print("\nNew Loan Prediction: Approved")
else:
    print("\nNew Loan Prediction: Rejected")


print("\nWeek 4 project completed successfully!")
