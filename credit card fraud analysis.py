# Libraries import 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    RocCurveDisplay,
    PrecisionRecallDisplay
)

import joblib

pd.set_option("display.max_columns", None)
sns.set_theme(style="whitegrid")

#loading the dataset 
file_path = "C:\sonali\synthetic_fraud_dataset.csv"

df = pd.read_csv(file_path)

print("Dataset shape:", df.shape)
df.head()

# Understanding the dataset 
print(df.info())
print("\nDuplicate rows:", df.duplicated().sum())
print("\nDuplicate Transaction IDs:", df["Transaction_ID"].duplicated().sum())
print("\nMissing values:\n", df.isnull().sum())
print("\nFraud distribution:\n", df["Fraud_Label"].value_counts())
# Timestamp conversion 
df["Timestamp"] = pd.to_datetime(
    df["Timestamp"],
    errors="coerce"
)

df["Transaction_Date"] = df["Timestamp"].dt.date
df["Transaction_Year"] = df["Timestamp"].dt.year
df["Transaction_Month_No"] = df["Timestamp"].dt.month
df["Transaction_Month"] = df["Timestamp"].dt.month_name()
df["Transaction_Day"] = df["Timestamp"].dt.day
df["Transaction_Hour"] = df["Timestamp"].dt.hour
df["Day_Name"] = df["Timestamp"].dt.day_name()

df["Risk_Level"] = pd.cut(
    df["Risk_Score"],
    bins=[-np.inf, 0.30, 0.70, np.inf],
    labels=["Low Risk", "Medium Risk", "High Risk"]
)

df["Transaction_Size"] = pd.cut(
    df["Transaction_Amount"],
    bins=[-np.inf, 50, 200, 500, np.inf],
    labels=["Small", "Medium", "Large", "Very Large"]
)

df["Fraud_Status"] = np.where(
    df["Fraud_Label"] == 1,
    "Fraud",
    "Genuine"
)

df.head()

# Important business KPIs
total_transactions = len(df)
fraud_transactions = df["Fraud_Label"].sum()
genuine_transactions = total_transactions - fraud_transactions

fraud_rate = (
    fraud_transactions / total_transactions
) * 100

total_amount = df["Transaction_Amount"].sum()

fraud_amount = df.loc[
    df["Fraud_Label"] == 1,
    "Transaction_Amount"
].sum()

print(f"Total Transactions: {total_transactions:,}")
print(f"Fraudulent Transactions: {fraud_transactions:,}")
print(f"Genuine Transactions: {genuine_transactions:,}")
print(f"Fraud Rate: {fraud_rate:.2f}%")
print(f"Total Transaction Amount: {total_amount:,.2f}")
print(f"Fraud Transaction Amount: {fraud_amount:,.2f}")

# Python EDA chaert 
# ferud distribution 
plt.figure(figsize=(7, 5))

ax = sns.countplot(
    data=df,
    x="Fraud_Status",
    hue="Fraud_Status",
    palette=["#2E86DE", "#E74C3C"],
    legend=False
)

plt.title("Fraud vs Genuine Transactions")
plt.xlabel("Transaction Status")
plt.ylabel("Number of Transactions")

for container in ax.containers:
    ax.bar_label(container, fmt="%d")

plt.tight_layout()
plt.show()

#Fraud rate by transaction type
transaction_type_analysis = (
    df.groupby("Transaction_Type", as_index=False)
      .agg(
          Total_Transactions=("Fraud_Label", "size"),
          Fraudulent_Transactions=("Fraud_Label", "sum")
      )
)

transaction_type_analysis["Fraud_Rate"] = (
    transaction_type_analysis["Fraudulent_Transactions"]
    / transaction_type_analysis["Total_Transactions"]
) * 100

transaction_type_analysis = transaction_type_analysis.sort_values(
    "Fraud_Rate",
    ascending=False
)

plt.figure(figsize=(10, 5))

sns.barplot(
    data=transaction_type_analysis,
    x="Transaction_Type",
    y="Fraud_Rate",
    hue="Transaction_Type",
    palette="Reds_r",
    legend=False
)

plt.title("Fraud Rate by Transaction Type")
plt.xlabel("Transaction Type")
plt.ylabel("Fraud Rate (%)")
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()

# Location-wise fraud rate
location_analysis = (
    df.groupby("Location", as_index=False)
      .agg(
          Total_Transactions=("Fraud_Label", "size"),
          Fraudulent_Transactions=("Fraud_Label", "sum")
      )
)

location_analysis["Fraud_Rate"] = (
    location_analysis["Fraudulent_Transactions"]
    / location_analysis["Total_Transactions"]
) * 100

location_analysis = location_analysis.sort_values(
    "Fraud_Rate",
    ascending=False
)

plt.figure(figsize=(10, 5))

sns.barplot(
    data=location_analysis,
    x="Location",
    y="Fraud_Rate",
    hue="Location",
    palette="rocket",
    legend=False
)

plt.title("Location-wise Fraud Rate")
plt.xlabel("Location")
plt.ylabel("Fraud Rate (%)")
plt.tight_layout()
plt.show() 
# Merchant category fraud rate
merchant_analysis = (
    df.groupby("Merchant_Category", as_index=False)
      .agg(
          Total_Transactions=("Fraud_Label", "size"),
          Fraudulent_Transactions=("Fraud_Label", "sum"),
          Fraud_Amount=(
              "Transaction_Amount",
              lambda x: x[df.loc[x.index, "Fraud_Label"] == 1].sum()
          )
      )
)

merchant_analysis["Fraud_Rate"] = (
    merchant_analysis["Fraudulent_Transactions"]
    / merchant_analysis["Total_Transactions"]
) * 100

merchant_analysis = merchant_analysis.sort_values(
    "Fraud_Rate",
    ascending=False
)

plt.figure(figsize=(11, 5))

sns.barplot(
    data=merchant_analysis,
    x="Merchant_Category",
    y="Fraud_Rate",
    hue="Merchant_Category",
    palette="magma",
    legend=False
)

plt.title("Fraud Rate by Merchant Category")
plt.xlabel("Merchant Category")
plt.ylabel("Fraud Rate (%)")
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()

#Failed transactions vs fraud
failed_analysis = (
    df.groupby("Failed_Transaction_Count_7d", as_index=False)
      .agg(
          Total_Transactions=("Fraud_Label", "size"),
          Fraudulent_Transactions=("Fraud_Label", "sum")
      )
)

failed_analysis["Fraud_Rate"] = (
    failed_analysis["Fraudulent_Transactions"]
    / failed_analysis["Total_Transactions"]
) * 100

plt.figure(figsize=(9, 5))

sns.lineplot(
    data=failed_analysis,
    x="Failed_Transaction_Count_7d",
    y="Fraud_Rate",
    marker="o",
    linewidth=2.5,
    color="#E74C3C"
)

plt.title("Failed Transactions and Fraud Rate")
plt.xlabel("Failed Transaction Count in Last 7 Days")
plt.ylabel("Fraud Rate (%)")
plt.tight_layout()
plt.show()

#. Monthly fraud trend
monthly_fraud = (
    df.groupby(
        ["Transaction_Year", "Transaction_Month_No"],
        as_index=False
    )
    .agg(
        Total_Transactions=("Fraud_Label", "size"),
        Fraudulent_Transactions=("Fraud_Label", "sum")
    )
)

monthly_fraud["Fraud_Rate"] = (
    monthly_fraud["Fraudulent_Transactions"]
    / monthly_fraud["Total_Transactions"]
) * 100

monthly_fraud["Month"] = pd.to_datetime(
    dict(
        year=monthly_fraud["Transaction_Year"],
        month=monthly_fraud["Transaction_Month_No"],
        day=1
    )
)

monthly_fraud = monthly_fraud.sort_values("Month")

plt.figure(figsize=(12, 5))

sns.lineplot(
    data=monthly_fraud,
    x="Month",
    y="Fraudulent_Transactions",
    marker="o",
    linewidth=2.5,
    color="#C0392B"
)

plt.title("Monthly Fraudulent Transaction Trend")
plt.xlabel("Month")
plt.ylabel("Fraudulent Transactions")
plt.tight_layout()
plt.show()

# Correlation heatmap
numeric_columns = [
    "Transaction_Amount",
    "Account_Balance",
    "IP_Address_Flag",
    "Previous_Fraudulent_Activity",
    "Daily_Transaction_Count",
    "Avg_Transaction_Amount_7d",
    "Failed_Transaction_Count_7d",
    "Card_Age",
    "Transaction_Distance",
    "Risk_Score",
    "Is_Weekend",
    "Fraud_Label"
]

correlation_matrix = df[numeric_columns].corr()

plt.figure(figsize=(13, 9))

sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0
)

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

# Machine learning model 
# Feature and target 
model_df = df.copy()

columns_to_drop = [
    "Transaction_ID",
    "User_ID",
    "Timestamp",
    "Transaction_Date",
    "Fraud_Status",
    "Risk_Level",
    "Transaction_Size"
]

X = model_df.drop(
    columns=columns_to_drop + ["Fraud_Label"],
    errors="ignore"
)

y = model_df["Fraud_Label"]

print("Feature shape:", X.shape)
print("Target distribution:")
print(y.value_counts(normalize=True))

# Identifying numerical and categorical features 
categorical_features = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

numerical_features = X.select_dtypes(
    include=["int64", "float64", "int32", "float32"]
).columns.tolist()

print("Categorical features:")
print(categorical_features)

print("\nNumerical features:")
print(numerical_features)

# Train - test split 
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", X_train.shape[0])
print("Testing records:", X_test.shape[0])

# preprocessing pipelines 
numeric_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ]
)

categorical_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=True
            )
        )
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            numeric_transformer,
            numerical_features
        ),
        (
            "categorical",
            categorical_transformer,
            categorical_features
        )
    ]
)
# Logistic Regression baseline model 
logistic_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42
            )
        )
    ]
)

logistic_model.fit(X_train, y_train)

logistic_predictions = logistic_model.predict(X_test)
logistic_probabilities = logistic_model.predict_proba(X_test)[:, 1]
# Evaluation 
print("Logistic Regression Results")
print("-" * 40)

print(
    "Accuracy:",
    round(
        accuracy_score(y_test, logistic_predictions),
        4
    )
)

print(
    "Precision:",
    round(
        precision_score(y_test, logistic_predictions),
        4
    )
)

print(
    "Recall:",
    round(
        recall_score(y_test, logistic_predictions),
        4
    )
)

print(
    "F1 Score:",
    round(
        f1_score(y_test, logistic_predictions),
        4
    )
)

print(
    "ROC-AUC:",
    round(
        roc_auc_score(y_test, logistic_probabilities),
        4
    )
)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        logistic_predictions
    )
)

# Random Forest model 
random_forest_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=250,
                max_depth=15,
                min_samples_split=10,
                min_samples_leaf=4,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)

random_forest_model.fit(X_train, y_train)

rf_predictions = random_forest_model.predict(X_test)
rf_probabilities = random_forest_model.predict_proba(X_test)[:, 1]

# Random Forest evaluation 
print("Random Forest Results")
print("-" * 40)

print(
    "Accuracy:",
    round(
        accuracy_score(y_test, rf_predictions),
        4
    )
)

print(
    "Precision:",
    round(
        precision_score(y_test, rf_predictions),
        4
    )
)

print(
    "Recall:",
    round(
        recall_score(y_test, rf_predictions),
        4
    )
)

print(
    "F1 Score:",
    round(
        f1_score(y_test, rf_predictions),
        4
    )
)

print(
    "ROC-AUC:",
    round(
        roc_auc_score(y_test, rf_probabilities),
        4
    )
)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        rf_predictions
    )
) 

# Confusion matrix
cm = confusion_matrix(
    y_test,
    rf_predictions
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Genuine", "Fraud"],
    yticklabels=["Genuine", "Fraud"]
)

plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()
plt.show()

# ROC and Precision-Recall curves 
# ROC Curve
fig, axes = plt.subplots(
    1,
    2,
    figsize=(14, 5)
)
roc_disp = RocCurveDisplay.from_predictions(
    y_test,
    rf_probabilities,
    ax=axes[0]
)
roc_disp.line_.set_color("#C0392B")
axes[0].set_title("Random Forest ROC Curve")

# Precision-Recall Curve
pr_disp = PrecisionRecallDisplay.from_predictions(
    y_test,
    rf_probabilities,
    ax=axes[1]
)
pr_disp.line_.set_color("#2E86C1")
axes[1].set_title("Random Forest Precision-Recall Curve")

plt.tight_layout()
plt.show()

# comparing the models 
model_comparison = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Random Forest"
    ],
    "Accuracy": [
        accuracy_score(y_test, logistic_predictions),
        accuracy_score(y_test, rf_predictions)
    ],
    "Precision": [
        precision_score(y_test, logistic_predictions),
        precision_score(y_test, rf_predictions)
    ],
    "Recall": [
        recall_score(y_test, logistic_predictions),
        recall_score(y_test, rf_predictions)
    ],
    "F1_Score": [
        f1_score(y_test, logistic_predictions),
        f1_score(y_test, rf_predictions)
    ],
    "ROC_AUC": [
        roc_auc_score(y_test, logistic_probabilities),
        roc_auc_score(y_test, rf_probabilities)
    ]
})

print(
    model_comparison.round(4)
)

# Prediction result export 
prediction_results = X_test.copy()

prediction_results["Actual_Fraud_Label"] = y_test.values
prediction_results["Predicted_Fraud_Label"] = rf_predictions
prediction_results["Fraud_Probability"] = rf_probabilities

prediction_results["Predicted_Status"] = np.where(
    prediction_results["Predicted_Fraud_Label"] == 1,
    "Fraud",
    "Genuine"
)

prediction_results.to_csv(
    "fraud_prediction_results.csv",
    index=False
)

print("Prediction file created successfully.")

# Saving the model 
joblib.dump(
    random_forest_model,
    "credit_card_fraud_model.pkl"
)

print("Model saved successfully.")