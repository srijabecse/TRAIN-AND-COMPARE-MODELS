
# ==========================================
# PROJECT: IRIS FLOWER CLASSIFICATION
# ==========================================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

# ==========================================
# TASK 1: LOAD AND INSPECT THE DATA
# ==========================================

print("\n========== TASK 1: DATA INSPECTION ==========")

# Load Iris Dataset
iris = load_iris()

X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target

df = X.copy()
df["Species"] = iris.target_names[y]

# Display first five rows
print("\nFirst Five Rows:")
print(df.head())

# Display dataset shape
print("\nDataset Shape:")
print(df.shape)

# Display column names
print("\nColumn Names:")
print(df.columns.tolist())

# Display data information
print("\nDataset Information:")
df.info()

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate rows
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Statistical description
print("\nStatistical Description:")
print(df.describe())

# ==========================================
# TASK 2: SPLIT THE DATA
# ==========================================

print("\n========== TASK 2: TRAIN TEST SPLIT ==========")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# ==========================================
# TASK 3: BUILD THREE MODELS
# ==========================================

print("\n========== TASK 3: MODEL TRAINING ==========")

models = {
    "KNN": make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=5)
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

results = {}

# Train and evaluate each model
for name, model in models.items():

    print("\n================================")
    print("MODEL:", name)
    print("================================")

    # Train model
    model.fit(X_train, y_train)

    # Predict test data
    y_pred = model.predict(X_test)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)

    results[name] = accuracy

    print("\nAccuracy:", accuracy)

    # Classification report
    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=iris.target_names
    ))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)

    print("\nConfusion Matrix:")
    print(cm)

    # Display confusion matrix
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=iris.target_names
    )

    disp.plot(cmap="Blues")
    plt.title(name + " - Confusion Matrix")
    plt.tight_layout()
    plt.show()

# ==========================================
# TASK 4: COMPARE MODEL ACCURACY
# ==========================================

print("\n========== MODEL COMPARISON ==========")

for name, accuracy in results.items():
    print(name, "Accuracy:", round(accuracy * 100, 2), "%")

# Find best model
best_model = max(results, key=results.get)

print("\nBest Performing Model:", best_model)
print("Best Accuracy:", round(results[best_model] * 100, 2), "%")

# Accuracy Comparison Bar Chart
plt.figure(figsize=(8, 5))

plt.bar(
    results.keys(),
    [value * 100 for value in results.values()],
    color=["skyblue", "orange", "green"]
)

plt.title("Iris Classification Model Accuracy")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 110)
plt.grid(axis="y")
plt.tight_layout()
plt.show()

# ==========================================
# TASK 5: FINAL FINDINGS
# ==========================================

print("\n========== FINAL FINDINGS ==========")

print("1. Iris dataset contains 150 flower samples.")

print("2. Three machine learning models were trained.")

print("3. The same stratified train/test split was used.")

print("4. Model performance was evaluated using accuracy,")
print("   confusion matrix and classification report.")

print("5. Best performing model:", best_model)

print("\nLIMITATION:")
print("Results may vary depending on the train/test split,")
print("model parameters and dataset characteristics.")

print("\n========== PROJECT COMPLETED SUCCESSFULLY ==========")
