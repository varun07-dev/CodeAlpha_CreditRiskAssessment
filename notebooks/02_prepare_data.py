import pandas as pd
from ucimlrepo import fetch_ucirepo

# Load dataset
credit_data = fetch_ucirepo(id=350)

X = credit_data.data.features
y = credit_data.data.targets

# Rename columns
column_names = {
    "X1": "LIMIT_BAL",
    "X2": "SEX",
    "X3": "EDUCATION",
    "X4": "MARRIAGE",
    "X5": "AGE",
    "X6": "PAY_0",
    "X7": "PAY_2",
    "X8": "PAY_3",
    "X9": "PAY_4",
    "X10": "PAY_5",
    "X11": "PAY_6",
    "X12": "BILL_AMT1",
    "X13": "BILL_AMT2",
    "X14": "BILL_AMT3",
    "X15": "BILL_AMT4",
    "X16": "BILL_AMT5",
    "X17": "BILL_AMT6",
    "X18": "PAY_AMT1",
    "X19": "PAY_AMT2",
    "X20": "PAY_AMT3",
    "X21": "PAY_AMT4",
    "X22": "PAY_AMT5",
    "X23": "PAY_AMT6"
}

X = X.rename(columns=column_names)

# Rename target
y = y.rename(columns={"Y": "DEFAULT"})

# Combine features and target
df = pd.concat([X, y], axis=1)

# Save dataset
df.to_csv("data/credit_default.csv", index=False)

print("Dataset saved successfully!")
print("Dataset shape:", df.shape)
print("\nUpdated column names:")
print(df.columns.tolist())

print("\nSaved file: data/credit_default.csv")