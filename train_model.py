import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression

# ==============================
# 1. LOAD DATASET
# ==============================
dataset = fetch_ucirepo(id=17)

X = dataset.data.features
y = dataset.data.targets

# Convert target labels (M,B) → (1,0)
y = y.replace({'M': 1, 'B': 0})

print(dataset.metadata)

# ==============================
# 2. TRAIN-TEST SPLIT
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==============================
# 3. FEATURE SCALING
# ==============================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==============================
# 4. MODEL TRAINING
# ==============================
model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train.values.ravel())

# ==============================
# 5. MODEL EVALUATION
# ==============================
y_pred = model.predict(X_test_scaled)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# ==============================
# 6. CONFUSION MATRIX
# ==============================
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ==============================
# 7. SAVE MODEL & SCALER
# ==============================
feature_names = X.columns.tolist()
joblib.dump(feature_names, "features.pkl")
joblib.dump(model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Model and scaler saved successfully.")
