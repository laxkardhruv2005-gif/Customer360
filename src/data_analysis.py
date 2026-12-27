import pandas as pd

# Load Cleaned Dataset
df = pd.read_csv("../dataset/customer_churn_cleaned.csv")

# Customer Churn Analysis
print("CUSTOMER CHURN ANALYSIS")

print("\nCustomer Churn Count:")
print(df["Churn"].value_counts())

print("\nCustomer Churn Percentage:")
print(df["Churn"].value_counts(normalize=True) * 100)

import matplotlib.pyplot as plt
import seaborn as sns

# Customer Churn Visualization

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Churn"
)

plt.title("Customer Churn Distribution")
plt.xlabel("Churn Status")
plt.ylabel("Number of Customers")

plt.savefig("../dashboard/churn_distribution.png")

plt.show()

# Contract-wise Churn Analysis

plt.figure(figsize=(9, 5))

sns.countplot(
    data=df,
    x="Contract",
    hue="Churn"
)

plt.title("Customer Churn by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")

plt.savefig("../dashboard/contract_churn.png")

plt.show()

# Contract-wise Churn Rate Analysis

contract_churn = pd.crosstab(
    df["Contract"],
    df["Churn"],
    normalize="index"
) * 100

print("\nContract-wise Churn Rate:")
print(contract_churn)

# Visualize Churn Rate

contract_churn["Yes"].plot(
    kind="bar",
    figsize=(8, 5)
)

plt.title("Churn Rate by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Churn Rate (%)")
plt.xticks(rotation=0)

plt.savefig("../dashboard/contract_churn_rate.png")

plt.show()

# Tenure Group Analysis

df["TenureGroup"] = pd.cut(
    df["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=[
        "0-12 Months",
        "13-24 Months",
        "25-48 Months",
        "49-72 Months"
    ]
)

# Calculate Churn Rate by Tenure

tenure_churn = pd.crosstab(
    df["TenureGroup"],
    df["Churn"],
    normalize="index"
) * 100

print("\nTenure-wise Churn Rate:")
print(tenure_churn)

# Create Visualization

tenure_churn["Yes"].plot(
    kind="bar",
    figsize=(9, 5)
)

plt.title("Customer Churn Rate by Tenure")
plt.xlabel("Customer Tenure")
plt.ylabel("Churn Rate (%)")
plt.xticks(rotation=0)

plt.savefig("../dashboard/tenure_churn.png")

plt.show()

# Payment Method Churn Analysis

payment_churn = pd.crosstab(
    df["PaymentMethod"],
    df["Churn"],
    normalize="index"
) * 100

print("\nPayment Method Churn Rate:")
print(payment_churn)

# Visualization

payment_churn["Yes"].sort_values().plot(
    kind="bar",
    figsize=(10, 5)
)

plt.title("Churn Rate by Payment Method")
plt.xlabel("Payment Method")
plt.ylabel("Churn Rate (%)")
plt.xticks(rotation=30)

plt.tight_layout()

plt.savefig("../dashboard/payment_churn.png")

plt.show()


# Monthly Charges Analysis

print("\nAverage Monthly Charges:")

print(df.groupby("Churn")["MonthlyCharges"].mean())

# Visualization

plt.figure(figsize=(9, 5))

sns.boxplot(
    data=df,
    x="Churn",
    y="MonthlyCharges"
)

plt.title("Monthly Charges vs Customer Churn")
plt.xlabel("Churn Status")
plt.ylabel("Monthly Charges")

plt.savefig("../dashboard/monthly_charges.png")

plt.show()


# Revenue Analysis

print("\n========== REVENUE ANALYSIS ==========")

# Total Revenue
total_revenue = df["MonthlyCharges"].sum()

print("Total Monthly Revenue:", round(total_revenue, 2))

# Revenue by Churn Status
revenue_analysis = df.groupby("Churn")["MonthlyCharges"].sum()

print("\nRevenue by Customer Status:")
print(revenue_analysis)

# Average Monthly Revenue
average_revenue = df.groupby("Churn")["MonthlyCharges"].mean()

print("\nAverage Monthly Charges:")
print(average_revenue)