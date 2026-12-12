import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

# Load dataset
df = pd.read_csv("data/credit_default.csv")

# Separate features and target
X = df.drop("DEFAULT", axis=1)
y = df["DEFAULT"]

# Identify categorical and numerical columns
categorical_features = ["SEX", "EDUCATION", "MARRIAGE"]

numerical_features = [
    col for col in X.columns
    if col not in categorical_features
]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create preprocessing transformer
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

# Fit only on training data
X_train_processed = preprocessor.fit_transform(X_train)

# Transform test data using the fitted transformer
X_test_processed = preprocessor.transform(X_test)

# Display results
print("Training data shape:", X_train_processed.shape)
print("Testing data shape:", X_test_processed.shape)

print("\nTraining target distribution:")
print(y_train.value_counts(normalize=True) * 100)

print("\nTesting target distribution:")
print(y_test.value_counts(normalize=True) * 100)

print("\nPreprocessing completed!")
