
import os
import joblib
import pandas as pd

# Keep this script in the same folder as the model and dataset.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "clinical_model.pkl")
DATASET_PATH = r"C:\Users\HP\Desktop\semantic project\mini project dataset.csv"

FEATURES = [
    "gender", "smoking", "age", "bmi", "HbA1c_level", "glucose",
    "cholesterol", "sleep_hours", "triglycerides", "physical_activity",
    "family_history", "stress_level", "low_hdl_cholesterol",
    "high_ldl_cholesterol", "blood_pressure", "high_blood_pressure",
    "sugar_consumption", "crp_level", "homocysteine_level",
    "systolic_bp", "diastolic_bp", "alcohol_intake", "salt_intake",
    "heart_rate", "hdl", "ldl", "education_level", "employment_status"
]

DISEASE_NAMES = {
    "N": "No significant predicted disease",
    "DI": "Diabetes",
    "HY": "Hypertension",
    "HT": "Heart Disease",
    "DI_HY": "Diabetes + Hypertension",
    "DI_HT": "Diabetes + Heart Disease",
    "HT_HY": "Heart Disease + Hypertension",
    "DI_HT_HY": "Diabetes + Hypertension + Heart Disease"
}

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}\n"
        "Place clinical_model.pkl in this project folder."
    )

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}\n"
        "Update DATASET_PATH to match your actual CSV filename."
    )

print("\nCLINICAL DECISION SUPPORT SYSTEM")
print("TESTING ALL 8 DISEASE COMBINATIONS")
print("=" * 65)

model = joblib.load(MODEL_PATH)
df = pd.read_csv(DATASET_PATH, low_memory=False)

if "sublabel" not in df.columns:
    raise ValueError("The dataset must contain the 'sublabel' column.")

missing = [f for f in FEATURES if f not in df.columns]
if missing:
    raise ValueError(f"Missing required dataset features: {missing}")

if not hasattr(model, "predict_proba"):
    raise ValueError("The loaded model does not support predict_proba().")

# Use the model's feature order when it provides one.
model_features = list(getattr(model, "feature_names_in_", FEATURES))
if set(model_features) != set(FEATURES):
    raise ValueError(
        "The model's input features do not match the 28 expected features.\n"
        f"Model features: {model_features}"
    )

classes = list(model.classes_)
print("Model classes:", classes)

rng_seed = 42
results = []

# Try genuine patient rows from each target class.
for target in DISEASE_NAMES:
    class_rows = df[df["sublabel"].astype(str) == target]

    if class_rows.empty:
        results.append({
            "target": target,
            "predicted": "NO DATA",
            "confidence": 0.0,
            "status": "No examples in dataset"
        })
        continue

    # Test up to 1,000 real rows from this class.
    sample = class_rows.sample(
        n=min(1000, len(class_rows)),
        random_state=rng_seed
    )

    X = sample[model_features]
    probabilities = model.predict_proba(X)
    predicted_indices = probabilities.argmax(axis=1)
    predicted_labels = [str(classes[i]) for i in predicted_indices]

    if target in classes:
        target_index = classes.index(target)
        target_scores = probabilities[:, target_index]
    else:
        target_scores = [0.0] * len(sample)

    # Prefer a real example the model actually classifies as this target.
    matching = [
        i for i, label in enumerate(predicted_labels)
        if label == target
    ]

    if matching:
        best = max(matching, key=lambda i: target_scores[i])
        status = "PREDICTED"
    else:
        # Show the closest tested example honestly, without forcing a label.
        best = max(range(len(sample)), key=lambda i: target_scores[i])
        status = "NOT PREDICTED in tested sample"

    results.append({
        "target": target,
        "predicted": predicted_labels[best],
        "confidence": float(target_scores[best]),
        "status": status
    })

print("\nRESULTS")
print("-" * 65)

for result in results:
    target = result["target"]
    predicted = result["predicted"]
    confidence = result["confidence"] * 100

    print(f"\nExpected combination : {DISEASE_NAMES[target]}")
    print(f"Expected class       : {target}")
    print(f"Model prediction     : {predicted}")
    print(f"Target-class score   : {confidence:.2f}%")
    print(f"Test status          : {result['status']}")

print("\n" + "=" * 65)
passed = sum(r["status"] == "PREDICTED" for r in results)
print(f"Combinations predicted in the tested samples: {passed}/8")

output_path = os.path.join(BASE_DIR, "combination_test_results.csv")
pd.DataFrame(results).to_csv(output_path, index=False)
print(f"Results saved to: {output_path}")
print("\nNote: This is a model demonstration, not a clinical diagnosis.")
