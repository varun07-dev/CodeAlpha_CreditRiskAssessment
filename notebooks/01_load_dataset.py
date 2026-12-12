from ucimlrepo import fetch_ucirepo

# Download the UCI dataset
credit_data = fetch_ucirepo(id=350)

# Separate input features and target
X = credit_data.data.features
y = credit_data.data.targets

# Display dataset information
print("Dataset shape:", X.shape)
print("\nFeature columns:")
print(X.columns.tolist())

print("\nTarget information:")
print(y.head())

print("\nFirst five records:")
print(X.head())

# Check missing values
print("\nMissing values:")
print(X.isnull().sum().sum())

# Check duplicate records
print("\nDuplicate records:")
print(X.duplicated().sum())

# Check target distribution
print("\nTarget distribution:")
print(y["Y"].value_counts())

# Check target percentages
print("\nTarget percentages:")
print(y["Y"].value_counts(normalize=True) * 100)

# Statistical summary
print("\nStatistical summary:")
print(X.describe())

# Investigate duplicate feature records
duplicate_mask = X.duplicated(keep=False)

duplicate_data = X.loc[duplicate_mask].copy()
duplicate_data["Y"] = y.loc[duplicate_mask, "Y"]

print("\nTotal rows involved in duplicate groups:")
print(duplicate_mask.sum())

print("\nDuplicate groups with conflicting target labels:")
conflicts = (
    duplicate_data.groupby(list(X.columns))["Y"]
    .nunique()
    .gt(1)
    .sum()
)

print(conflicts)