# train_model.py
import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# ==============================
# 1. Load dataset
# =============================
df = pd.read_csv("dataset.csv")

# Features (landmark coordinates) → everything except "label"
X = df.drop(columns=["label"]).values

# Labels (gesture names)
y = df["label"].values

# ==============================
# 2. Encode labels
# ==============================
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# ==============================
# 3. Normalize features
# ==============================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==============================
# 4. Train-test split
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# ==============================
# 5. Train RandomForest model
# ==============================
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# ==============================
# 6. Evaluate model
# ==============================
y_pred = model.predict(X_test)
print("\n📊 Classification Report:\n")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))
print("\n🔎 Confusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))

# ==============================
# 7. Save trained model + utils
# ==============================
os.makedirs("models", exist_ok=True)
joblib.dump({"model": model, "scaler": scaler}, "models/gesture_model.joblib")
joblib.dump(label_encoder, "models/label_encoder.joblib")

print("\n✅ Model trained and saved in 'models/' folder!")
