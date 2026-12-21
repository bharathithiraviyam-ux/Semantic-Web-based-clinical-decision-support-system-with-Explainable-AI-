
"""
Clinical decision-support recommendations for the academic prototype.

Recommendations are based on submitted patient observations and semantic
rule findings. They are educational prompts, not personalized treatment.
"""

from __future__ import annotations


def _num(patient_data: dict, key: str, default: float = 0.0) -> float:
    try:
        value = patient_data.get(key, default)
        if value is None or str(value).strip() == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _text(patient_data: dict, key: str) -> str:
    value = patient_data.get(key, "")
    return str(value).strip().casefold() if value is not None else ""


def generate_recommendations(prediction, patient_data, semantic_result=None):
    if not isinstance(patient_data, dict):
        patient_data = {}

    if not isinstance(semantic_result, dict):
        semantic_result = {}

    recommendations = []
    seen = set()

    def add(message):
        if message not in seen:
            seen.add(message)
            recommendations.append(message)

    # Diabetes-related observations
    hba1c = _num(patient_data, "HbA1c_level")
    glucose = _num(patient_data, "glucose")

    if hba1c >= 5.7 or glucose >= 100:
        add(
            "Discuss the HbA1c and glucose results with a qualified healthcare "
            "professional. Interpretation depends on measurement conditions "
            "and confirmatory testing."
        )
        add(
            "Follow a healthcare professional's advice about repeat glucose "
            "or HbA1c monitoring."
        )

    # Blood-pressure observations
    systolic = _num(patient_data, "systolic_bp")
    diastolic = _num(patient_data, "diastolic_bp")

    if (
        systolic >= 130
        or diastolic >= 80
        or _text(patient_data, "high_blood_pressure") == "yes"
    ):
        add(
            "Repeat blood-pressure measurements using an appropriate technique "
            "and discuss persistently elevated readings with a healthcare professional."
        )

    # Cholesterol and lipid observations
    cholesterol = _num(patient_data, "cholesterol")
    ldl = _num(patient_data, "ldl")
    hdl = _num(patient_data, "hdl")
    triglycerides = _num(patient_data, "triglycerides")

    if (
        cholesterol >= 200
        or ldl >= 130
        or (0 < hdl < 40)
        or triglycerides >= 150
        or _text(patient_data, "high_ldl_cholesterol") == "yes"
        or _text(patient_data, "low_hdl_cholesterol") == "yes"
    ):
        add(
            "Discuss the lipid profile and overall cardiovascular risk with "
            "a healthcare professional. Appropriate targets depend on individual circumstances."
        )

    # BMI observation
    if _num(patient_data, "bmi") >= 25:
        add(
            "If appropriate, discuss sustainable nutrition and weight-management "
            "options with a healthcare professional. BMI is a screening measure, "
            "not a diagnosis."
        )

    # Lifestyle and background observations
    if _text(patient_data, "smoking") == "current":
        add(
            "Smoking cessation support may be helpful; discuss available options "
            "with a healthcare professional."
        )

    if _text(patient_data, "physical_activity") == "low":
        add(
            "Consider gradually increasing regular physical activity if medically appropriate."
        )

    if _text(patient_data, "family_history") == "yes":
        add(
            "Share relevant family history with a healthcare professional when "
            "reviewing personal risk factors."
        )

    if _text(patient_data, "sugar_consumption") == "high":
        add(
            "Consider reviewing added-sugar intake and balanced dietary choices "
            "with a qualified health professional."
        )

    if _text(patient_data, "stress_level") == "high":
        add(
            "Consider practical stress-management strategies and seek support "
            "if stress is affecting daily life."
        )

    sleep_hours = _num(patient_data, "sleep_hours")
    if 0 < sleep_hours < 6:
        add(
            "Review sleep duration and quality. Consider discussing persistent "
            "sleep problems with a healthcare professional."
        )

    if _num(patient_data, "salt_intake") > 5:
        add(
            "If salt intake is measured in grams per day, discuss excess salt "
            "intake with a healthcare professional. Verify the input unit first."
        )

    # Semantic rule findings
    rules = semantic_result.get("rules", [])
    if isinstance(rules, list) and rules:
        add(
            f"The semantic rule engine matched {len(rules)} rule(s). Review "
            "the Triggered Clinical Rules and Important Risk Factors sections."
        )

    # Model prediction findings
    prediction_tokens = set(str(prediction).upper().split("_"))

    if "DI" in prediction_tokens:
        add(
            "The model flagged a diabetes-related class. This prediction requires "
            "appropriate clinical assessment and is not a diagnosis."
        )

    if "HY" in prediction_tokens:
        add(
            "The model flagged a hypertension-related class. Blood-pressure status "
            "should be assessed using appropriate repeated measurements and "
            "professional clinical assessment."
        )

    if "HT" in prediction_tokens:
        add(
            "The model flagged a heart-disease-related class. A qualified healthcare "
            "professional can assess cardiovascular risk when clinically indicated."
        )

    if not recommendations:
        add(
            "No configured recommendation rule matched these inputs. Review the "
            "entered values and discuss any health concerns with a qualified professional."
        )

    add(
        "This academic prototype provides educational decision support only. "
        "It cannot diagnose disease or replace a qualified healthcare professional."
    )

    return recommendations
