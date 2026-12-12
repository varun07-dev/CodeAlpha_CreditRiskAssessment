
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

# Load dataset
df = pd.read_csv("data/credit_default.csv")

X = df.drop("DEFAULT", axis=1)
y = df["DEFAULT"]

# Recreate the same train-test split used during training
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Load trained models
model_files = {
    "Logistic Regression": "models/logistic_regression.pkl",
    "Decision Tree": "models/decision_tree.pkl",
    "Random Forest": "models/random_forest.pkl"
}

results = []

# Create plots
fig_cm, axes_cm = plt.subplots(1, 3, figsize=(15, 4))
fig_roc, ax_roc = plt.subplots(figsize=(8, 6))

for index, (name, filename) in enumerate(model_files.items()):

    model = joblib.load(filename)

    # Predictions
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    # Calculate metrics
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)
    roc_auc = roc_auc_score(y_test, probabilities)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": roc_auc
    })

    # Confusion matrix
    cm = confusion_matrix(y_test, predictions)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No Default", "Default"]
    )

    display.plot(ax=axes_cm[index], colorbar=False)
    axes_cm[index].set_title(name)
    axes_cm[index].tick_params(axis="x", rotation=20)

    # ROC curve
    RocCurveDisplay.from_predictions(
        y_test,
        probabilities,
        name=name,
        ax=ax_roc
    )

    print(f"\n{name}")
    print("Confusion Matrix:")
    print(cm)

# Save comparison results
results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

results_df.to_csv("results/model_comparison.csv", index=False)

# Save confusion matrices
fig_cm.tight_layout()
fig_cm.savefig("results/confusion_matrices.png")
plt.close(fig_cm)

# Save ROC curves
ax_roc.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")
ax_roc.set_title("ROC Curve Comparison")
ax_roc.legend()

fig_roc.tight_layout()
fig_roc.savefig("results/roc_curves.png")
plt.close(fig_roc)

print("\nEvaluation completed!")
print("Results saved in the results folder.")
