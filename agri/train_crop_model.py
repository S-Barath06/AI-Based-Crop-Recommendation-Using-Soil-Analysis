import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv("data/crop_recommendation.csv")

X = df.drop("label", axis=1)
y = df["label"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train model
model = RandomForestClassifier(n_estimators=300, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("✅ Model trained successfully!")
print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Save model
Path("models").mkdir(exist_ok=True)
joblib.dump(model, "models/crop_pipeline.joblib")

# Fertilizer mapping (simple dictionary)
fertilizer_map = {
    "rice": "Urea + DAP + MOP, organic manure",
    "maize": "NPK basal + top-dress Urea",
    "chickpea": "DAP basal, Rhizobium inoculation",
    "cotton": "Balanced NPK with Potash; FYM",
    "coffee": "Organic compost + NPK",
    "banana": "High Potash fertilizer + FYM",
    "wheat": "NPK + urea split doses",
    "pomegranate": "Organic manure + micro-nutrients",
    # add more crops if needed
}
joblib.dump(fertilizer_map, "models/fertilizer_map.joblib")

print("✅ Model and fertilizer map saved in /models/")
