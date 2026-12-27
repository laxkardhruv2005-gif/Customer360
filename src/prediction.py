import pandas as pd

# Load cleaned dataset
df = pd.read_csv("../dataset/customer_churn_cleaned.csv")

# Check dataset
print("Dataset Shape:", df.shape)

print("\nDataset Columns:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum().sum())

print("\nFirst 5 Rows:")
print(df.head())


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

# Separate input and output
X = df.drop(['Churn', 'customerID'], axis=1)
y = df['Churn']

# Identify numerical and categorical columns
numerical_columns = X.select_dtypes(include=['int64', 'float64']).columns
categorical_columns = X.select_dtypes(include=['object']).columns

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_columns),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_columns)
    ]
)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)
print("Preprocessing completed successfully!")

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Create Logistic Regression pipeline
logistic_model = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000))
])

# Train model
logistic_model.fit(X_train, y_train)

# Make predictions
y_pred = logistic_model.predict(X_test)

# Model evaluation
accuracy = accuracy_score(y_test, y_pred)

print("\nLogistic Regression Results")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

from sklearn.tree import DecisionTreeClassifier

# Create Decision Tree Pipeline
decision_tree_model = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', DecisionTreeClassifier(
        max_depth=5,
        random_state=42,
        class_weight='balanced'
    ))
])

# Train Model
decision_tree_model.fit(X_train, y_train)

# Predictions
tree_pred = decision_tree_model.predict(X_test)

# Evaluation
tree_accuracy = accuracy_score(y_test, tree_pred)

print("\nDecision Tree Results")
print("Accuracy:", round(tree_accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, tree_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, tree_pred))

import joblib
import os

# Create models folder
os.makedirs("../models", exist_ok=True)

# Save both models
joblib.dump(logistic_model, "../models/logistic_model.pkl")
joblib.dump(decision_tree_model, "../models/decision_tree_model.pkl")

print("\nBoth models saved successfully!")
