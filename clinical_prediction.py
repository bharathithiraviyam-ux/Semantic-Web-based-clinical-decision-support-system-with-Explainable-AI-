import joblib
import pandas as pd


# ============================================================
# LOAD MODELS
# ============================================================

diabetes_model = joblib.load("diabetes_model.pkl")
hypertension_model = joblib.load("hypertension_model.pkl")
heart_disease_model = joblib.load("heart_disease_model.pkl")


# ============================================================
# PATIENT INPUT
# ============================================================

print("=" * 65)
print("          CLINICAL DISEASE PREDICTION SYSTEM")
print("=" * 65)

print("\nEnter Patient Information\n")


gender = input("Gender (Female/Male): ")

smoking = input(
    "Smoking (Current/Former/Never): "
)

age = float(input("Age: "))

bmi = float(input("BMI: "))

HbA1c_level = float(input("HbA1c Level: "))

glucose = float(input("Glucose: "))

cholesterol = float(input("Cholesterol: "))

sleep_hours = float(input("Sleep Hours: "))

triglycerides = float(input("Triglycerides: "))

physical_activity = input(
    "Physical Activity (High/Low/Moderate): "
)

family_history = input(
    "Family History (No/Yes): "
)

stress_level = input(
    "Stress Level (High/Low/Medium): "
)

low_hdl_cholesterol = input(
    "Low HDL Cholesterol (No/Yes): "
)

high_ldl_cholesterol = input(
    "High LDL Cholesterol (No/Yes): "
)

blood_pressure = float(input("Blood Pressure: "))

high_blood_pressure = input(
    "High Blood Pressure (No/Yes): "
)

sugar_consumption = input(
    "Sugar Consumption (High/Low/Medium): "
)

crp_level = float(input("CRP Level: "))

homocysteine_level = float(
    input("Homocysteine Level: ")
)

systolic_bp = float(
    input("Systolic BP: ")
)

diastolic_bp = float(
    input("Diastolic BP: ")
)

alcohol_intake = float(
    input("Alcohol Intake: ")
)

salt_intake = float(
    input("Salt Intake: ")
)

heart_rate = float(
    input("Heart Rate: ")
)

hdl = float(input("HDL: "))

ldl = float(input("LDL: "))

education_level = input(
    "Education Level (Primary/Secondary/Tertiary): "
)

employment_status = input(
    "Employment Status (Employed/Retired/Unemployed): "
)


# ============================================================
# CREATE PATIENT DATAFRAME
# ============================================================

patient_data = pd.DataFrame([{

    "gender": gender,
    "smoking": smoking,
    "age": age,
    "bmi": bmi,
    "HbA1c_level": HbA1c_level,
    "glucose": glucose,
    "cholesterol": cholesterol,
    "sleep_hours": sleep_hours,
    "triglycerides": triglycerides,
    "physical_activity": physical_activity,
    "family_history": family_history,
    "stress_level": stress_level,
    "low_hdl_cholesterol": low_hdl_cholesterol,
    "high_ldl_cholesterol": high_ldl_cholesterol,
    "blood_pressure": blood_pressure,
    "high_blood_pressure": high_blood_pressure,
    "sugar_consumption": sugar_consumption,
    "crp_level": crp_level,
    "homocysteine_level": homocysteine_level,
    "systolic_bp": systolic_bp,
    "diastolic_bp": diastolic_bp,
    "alcohol_intake": alcohol_intake,
    "salt_intake": salt_intake,
    "heart_rate": heart_rate,
    "hdl": hdl,
    "ldl": ldl,
    "education_level": education_level,
    "employment_status": employment_status

}])


# ============================================================
# PREDICTION FUNCTION
# ============================================================

def get_probability(model, data):

    probabilities = model.predict_proba(data)[0]

    classes = model.classes_

    # Find probability corresponding to class 1
    if 1 in classes:
        index = list(classes).index(1)
        return probabilities[index]

    return 0.0


# ============================================================
# GET PREDICTIONS
# ============================================================

diabetes_probability = get_probability(
    diabetes_model,
    patient_data
)

hypertension_probability = get_probability(
    hypertension_model,
    patient_data
)

heart_probability = get_probability(
    heart_disease_model,
    patient_data
)


# ============================================================
# THRESHOLD
# ============================================================

THRESHOLD = 0.50


diabetes_prediction = (
    diabetes_probability >= THRESHOLD
)

hypertension_prediction = (
    hypertension_probability >= THRESHOLD
)

heart_prediction = (
    heart_probability >= THRESHOLD
)


# ============================================================
# DISPLAY PROBABILITIES
# ============================================================

print("\n")
print("=" * 65)
print("                 MODEL PROBABILITIES")
print("=" * 65)

print(
    f"Diabetes       : {diabetes_probability:.2%}"
)

print(
    f"Hypertension   : {hypertension_probability:.2%}"
)

print(
    f"Heart Disease  : {heart_probability:.2%}"
)


# ============================================================
# INDIVIDUAL PREDICTIONS
# ============================================================

print("\n")
print("=" * 65)
print("                 INDIVIDUAL PREDICTIONS")
print("=" * 65)

print(
    "Diabetes       :",
    "YES" if diabetes_prediction else "NO"
)

print(
    "Hypertension   :",
    "YES" if hypertension_prediction else "NO"
)

print(
    "Heart Disease  :",
    "YES" if heart_prediction else "NO"
)


# ============================================================
# DISEASE COMBINATION
# ============================================================

predicted_diseases = []


if diabetes_prediction:
    predicted_diseases.append("Diabetes")


if hypertension_prediction:
    predicted_diseases.append("Hypertension")


if heart_prediction:
    predicted_diseases.append("Heart Disease")


print("\n")
print("=" * 65)
print("                 FINAL RESULT")
print("=" * 65)


if len(predicted_diseases) == 0:

    print("No significant predicted disease")

else:

    print("Predicted Conditions:")

    for disease in predicted_diseases:
        print("  ✓", disease)

    print("\nDisease Combination:")
    print(" + ".join(predicted_diseases))


print("=" * 65)