import pandas as pd
import numpy as np

# Load Dataset
df = pd.read_csv("../dataset/customer_churn.csv")

# Display first 5 records
print("CUSTOMER DATA")
print(df.head())

# Dataset rows and columns
print("\nDataset Shape:")
print(df.shape)

# Column names
print("\nColumn Names:")
print(df.columns.tolist())

# Dataset information
print("\nDataset Information:")
df.info()


# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Check data types
print("\nData Types:")
print(df.dtypes)

# Check TotalCharges data type
print("\nBefore Cleaning:")
print(df["TotalCharges"].dtype)

# Remove extra spaces
df["TotalCharges"] = df["TotalCharges"].str.strip()

# Convert string into numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Check missing values again
print("\nAfter Conversion:")
print("Missing TotalCharges:",
      df["TotalCharges"].isnull().sum())

# Display missing records
print("\nMissing Records:")
print(df[df["TotalCharges"].isnull()])


# Handle missing TotalCharges
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# Verify missing values
print("\nAfter Handling Missing Values:")
print(df["TotalCharges"].isnull().sum())

# Check data type
print("\nTotalCharges Data Type:")
print(df["TotalCharges"].dtype)

# Save cleaned dataset
df.to_csv("../dataset/customer_churn_cleaned.csv", index=False)

print("\nCleaned Dataset Saved Successfully!")