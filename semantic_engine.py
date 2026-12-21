
"""
Semantic rule evaluation for the Clinical Decision Support System.

Returns:
    risk_factors: list[str]
    rules: list[dict[str, str]]
    concepts: list[str]
    reasoning_summary: str

These are educational screening rules, not a medical diagnosis or a
substitute for a validated OWL reasoner.
"""

from __future__ import annotations
from typing import Any


def _number(patient_data: dict, key: str, default: float = 0.0) -> float:
    try:
        value = patient_data.get(key, default)
        if value is None or str(value).strip() == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _text(patient_data: dict, key: str, default: str = "") -> str:
    value = patient_data.get(key, default)
    return str(value).strip().casefold() if value is not None else default.casefold()


def semantic_reasoning(
    patient_data: dict[str, Any],
    prediction: str | None = None
) -> dict[str, Any]:

    if not isinstance(patient_data, dict):
        raise TypeError("semantic_reasoning expects patient_data as a dictionary.")

    risk_factors: list[str] = []
    rules: list[dict[str, str]] = []
    concepts: list[str] = [
        "PatientObservation",
        "ClinicalRiskAssessment",
        "RuleBasedEvaluation",
    ]

    def add_rule(
        rule_id: str,
        label: str,
        description: str,
        factor: str,
        concept: str
    ) -> None:
        rules.append({
            "rule": f"{rule_id}: {label}",
            "description": description,
        })
        risk_factors.append(factor)
        if concept not in concepts:
            concepts.append(concept)

    # --------------------------------------------------------
    # DIABETES-RELATED SCREENING RULES
    # --------------------------------------------------------
    hba1c = _number(patient_data, "HbA1c_level")
    glucose = _number(patient_data, "glucose")
    bmi = _number(patient_data, "bmi")

    if hba1c >= 6.5:
        add_rule(
            "DI-01",
            "HbA1c above configured threshold",
            f"HbA1c is {hba1c:g}%. The configured screening threshold is "
            "6.5% or higher; clinical assessment and confirmation are needed.",
            f"HbA1c screening value is elevated ({hba1c:g}%).",
            "ElevatedHbA1cObservation",
        )
    elif 5.7 <= hba1c < 6.5:
        add_rule(
            "DI-02",
            "HbA1c in elevated screening range",
            f"HbA1c is {hba1c:g}%, within the configured 5.7–6.4% "
            "screening range.",
            f"HbA1c is in the elevated screening range ({hba1c:g}%).",
            "ElevatedHbA1cObservation",
        )

    if glucose >= 126:
        add_rule(
            "DI-03",
            "Glucose above configured threshold",
            f"Glucose is {glucose:g} mg/dL. A value of 126 mg/dL or higher "
            "can meet a diabetes screening threshold when fasting; "
            "measurement conditions and confirmation matter.",
            f"Glucose screening value is elevated ({glucose:g} mg/dL).",
            "ElevatedGlucoseObservation",
        )
    elif 100 <= glucose < 126:
        add_rule(
            "DI-04",
            "Glucose in elevated fasting screening range",
            f"Glucose is {glucose:g} mg/dL, within the configured "
            "100–125 mg/dL fasting screening range.",
            f"Glucose is in the elevated fasting screening range "
            f"({glucose:g} mg/dL).",
            "ElevatedGlucoseObservation",
        )

    if bmi >= 30:
        add_rule(
            "GEN-01",
            "BMI in obesity screening range",
            f"BMI is {bmi:g}; BMI is a screening measure and must be "
            "interpreted in context.",
            f"BMI is elevated ({bmi:g}).",
            "ElevatedBMIObservation",
        )

    # --------------------------------------------------------
    # BLOOD-PRESSURE SCREENING RULES
    # --------------------------------------------------------
    systolic = _number(patient_data, "systolic_bp")
    diastolic = _number(patient_data, "diastolic_bp")
    bp_flag = _text(patient_data, "high_blood_pressure")

    if systolic >= 140 or diastolic >= 90 or bp_flag == "yes":
        why = []
        if systolic >= 140:
            why.append(f"systolic BP {systolic:g} mmHg")
        if diastolic >= 90:
            why.append(f"diastolic BP {diastolic:g} mmHg")
        if bp_flag == "yes":
            why.append("high-blood-pressure field is marked Yes")

        details = "; ".join(why)

        add_rule(
            "HY-01",
            "Blood-pressure risk flag",
            "Blood-pressure screening condition met: " + details +
            ". Repeated measurements and clinical context are important.",
            "Blood-pressure screening flag: " + details + ".",
            "ElevatedBloodPressureObservation",
        )

    elif systolic >= 130 or diastolic >= 80:
        add_rule(
            "HY-02",
            "Blood pressure above normal reference",
            f"Blood pressure is {systolic:g}/{diastolic:g} mmHg. "
            "Interpret using the applicable clinical guideline.",
            f"Blood pressure is above the usual normal reference "
            f"({systolic:g}/{diastolic:g} mmHg).",
            "AboveNormalBloodPressureObservation",
        )

    # --------------------------------------------------------
    # LIPID AND CARDIOVASCULAR SCREENING RULES
    # --------------------------------------------------------
    total_chol = _number(patient_data, "cholesterol")
    ldl = _number(patient_data, "ldl")
    hdl = _number(patient_data, "hdl")
    triglycerides = _number(patient_data, "triglycerides")

    if total_chol >= 200:
        add_rule(
            "CV-01",
            "Total cholesterol at or above desirable boundary",
            f"Total cholesterol is {total_chol:g} mg/dL. Values below "
            "200 mg/dL are commonly considered desirable, but overall "
            "risk determines interpretation.",
            f"Total cholesterol is elevated ({total_chol:g} mg/dL).",
            "ElevatedTotalCholesterolObservation",
        )

    if ldl >= 130:
        add_rule(
            "CV-02",
            "LDL cholesterol elevated",
            f"LDL is {ldl:g} mg/dL, above the configured 130 mg/dL flag.",
            f"LDL cholesterol is elevated ({ldl:g} mg/dL).",
            "ElevatedLDLObservation",
        )

    if 0 < hdl < 40 or _text(patient_data, "low_hdl_cholesterol") == "yes":
        add_rule(
            "CV-03",
            "Low HDL cholesterol flag",
            f"HDL is {hdl:g} mg/dL and/or the low-HDL field is marked Yes.",
            f"Low HDL cholesterol flag is present (HDL: {hdl:g} mg/dL).",
            "LowHDLObservation",
        )

    if triglycerides >= 150:
        add_rule(
            "CV-04",
            "Triglycerides elevated",
            f"Triglycerides are {triglycerides:g} mg/dL; fasting status "
            "can affect interpretation.",
            f"Triglycerides are elevated ({triglycerides:g} mg/dL).",
            "ElevatedTriglyceridesObservation",
        )

    if _text(patient_data, "high_ldl_cholesterol") == "yes":
        add_rule(
            "CV-05",
            "High LDL categorical flag",
            "The high-LDL-cholesterol field is marked Yes.",
            "High LDL cholesterol is marked Yes in the patient input.",
            "HighLDLFlag",
        )

    # --------------------------------------------------------
    # LIFESTYLE AND CONTEXTUAL RULES
    # --------------------------------------------------------
    if _text(patient_data, "smoking") == "current":
        add_rule(
            "LIFE-01",
            "Current smoking reported",
            "The smoking field is marked Current.",
            "Current smoking is reported.",
            "CurrentSmokingObservation",
        )

    if _text(patient_data, "physical_activity") == "low":
        add_rule(
            "LIFE-02",
            "Low physical activity reported",
            "The physical-activity field is marked Low.",
            "Low physical activity is reported.",
            "LowPhysicalActivityObservation",
        )

    if _text(patient_data, "family_history") == "yes":
        add_rule(
            "CTX-01",
            "Family history reported",
            "The family-history field is marked Yes. This is contextual "
            "risk information, not a diagnosis.",
            "Family history is reported.",
            "FamilyHistoryObservation",
        )

    if _text(patient_data, "stress_level") == "high":
        add_rule(
            "LIFE-03",
            "High stress reported",
            "The stress-level field is marked High.",
            "High stress level is reported.",
            "HighStressObservation",
        )

    if _text(patient_data, "sugar_consumption") == "high":
        add_rule(
            "LIFE-04",
            "High sugar consumption reported",
            "The sugar-consumption field is marked High.",
            "High sugar consumption is reported.",
            "HighSugarConsumptionObservation",
        )

    if bp_flag == "yes" and "HighBloodPressureFlag" not in concepts:
        concepts.append("HighBloodPressureFlag")

    if (
        _text(patient_data, "low_hdl_cholesterol") == "yes"
        and "LowHDLFlag" not in concepts
    ):
        concepts.append("LowHDLFlag")

    salt = _number(patient_data, "salt_intake")
    if salt > 5:
        add_rule(
            "LIFE-05",
            "Salt intake above configured flag",
            f"Salt intake is {salt:g}. This rule assumes grams per day; "
            "verify the unit used by your form and dataset.",
            f"Salt intake may be above 5 g/day if the entered unit is "
            f"grams/day ({salt:g}).",
            "HighSaltIntakeObservation",
        )

    sleep = _number(patient_data, "sleep_hours")
    if 0 < sleep < 6:
        add_rule(
            "LIFE-06",
            "Short sleep duration reported",
            f"Sleep duration is {sleep:g} hours. This is a contextual "
            "lifestyle flag, not a diagnosis.",
            f"Sleep duration is below 6 hours ({sleep:g} hours).",
            "ShortSleepObservation",
        )

    age = _number(patient_data, "age")
    if age >= 45:
        add_rule(
            "CTX-02",
            "Age-related risk context",
            f"Age is {age:g} years. Age is a contextual risk factor and "
            "should not be interpreted alone.",
            f"Age-related risk context: age {age:g} years.",
            "AgeRelatedRiskContext",
        )

    crp = _number(patient_data, "crp_level")
    if crp >= 3:
        add_rule(
            "CV-06",
            "CRP above configured screening flag",
            f"CRP is {crp:g}. Confirm units and laboratory reference "
            "range before interpretation.",
            f"CRP is at or above the configured flag ({crp:g}; "
            "unit/reference range must be confirmed).",
            "ElevatedCRPObservation",
        )

    homocysteine = _number(patient_data, "homocysteine_level")
    if homocysteine > 15:
        add_rule(
            "CV-07",
            "Homocysteine above configured flag",
            f"Homocysteine is {homocysteine:g}. Confirm units and "
            "laboratory reference range.",
            f"Homocysteine is above the configured flag ({homocysteine:g}; "
            "unit/reference range must be confirmed).",
            "ElevatedHomocysteineObservation",
        )

    # --------------------------------------------------------
    # MODEL AND INPUT CONSISTENCY CHECK
    # --------------------------------------------------------
    predicted_tokens = set(str(prediction or "").upper().split("_"))

    disease_rule_codes = {
        "DI": ("DI-01", "DI-02", "DI-03", "DI-04"),
        "HY": ("HY-01", "HY-02"),
        "HT": ("CV-01", "CV-02", "CV-03", "CV-04", "CV-05", "CV-06", "CV-07"),
    }

    code_to_name = {
        "DI": "diabetes-related",
        "HY": "hypertension-related",
        "HT": "heart-disease-related",
    }

    for code in ("DI", "HY", "HT"):
        if code not in predicted_tokens:
            continue

        prefixes = disease_rule_codes[code]
        matching_input_rule = any(
            str(item.get("rule", "")).startswith(prefixes)
            for item in rules
        )

        if not matching_input_rule:
            rules.append({
                "rule": f"MODEL-CHECK-{code}: Prediction requires input/rule review",
                "description": (
                    f"The machine-learning model predicted a {code_to_name[code]} "
                    "class, but the configured input-based screening rules for "
                    "this category did not trigger. Review the entered values, "
                    "measurement units, and model output. This is not a confirmed diagnosis."
                ),
            })

            if code == "DI":
                risk_factors.append(
                    "The model flagged a diabetes-related class, but configured "
                    "glucose/HbA1c screening rules did not match; review inputs "
                    "and testing context."
                )
            elif code == "HY":
                risk_factors.append(
                    "The model flagged a hypertension-related class, but configured "
                    "blood-pressure screening rules did not match; recheck BP "
                    "values and units."
                )
            else:
                risk_factors.append(
                    "The model flagged a heart-disease-related class, but configured "
                    "lipid/cardiovascular screening rules did not match; review "
                    "cardiovascular inputs and context."
                )

            concepts.append(f"ModelFlag{code}NeedsReview")

    # --------------------------------------------------------
    # OBSERVATION CONCEPTS
    # --------------------------------------------------------
    feature_concepts = {
        "age": "AgeObservation",
        "bmi": "BMIObservation",
        "HbA1c_level": "HbA1cObservation",
        "glucose": "GlucoseObservation",
        "cholesterol": "TotalCholesterolObservation",
        "systolic_bp": "SystolicBloodPressureObservation",
        "diastolic_bp": "DiastolicBloodPressureObservation",
        "hdl": "HDLObservation",
        "ldl": "LDLObservation",
        "triglycerides": "TriglyceridesObservation",
        "smoking": "SmokingStatusObservation",
        "physical_activity": "PhysicalActivityObservation",
        "family_history": "FamilyHistoryContext",
        "stress_level": "StressLevelObservation",
        "sleep_hours": "SleepDurationObservation",
        "high_blood_pressure": "BloodPressureStatusObservation",
        "low_hdl_cholesterol": "HDLStatusObservation",
        "high_ldl_cholesterol": "LDLStatusObservation",
    }

    for key, concept in feature_concepts.items():
        if key in patient_data and concept not in concepts:
            concepts.append(concept)

    # Remove duplicates while preserving order.
    risk_factors = list(dict.fromkeys(risk_factors))
    concepts = list(dict.fromkeys(concepts))

    if rules:
        summary = (
            f"Rule evaluation processed {len(patient_data)} patient input field(s) "
            f"and returned {len(rules)} rule result(s), including any model/input "
            f"consistency checks. {len(risk_factors)} risk/context finding(s) were "
            "identified. These are screening flags, not a diagnosis."
        )
    else:
        summary = (
            f"Semantic rule evaluation processed {len(patient_data)} patient input "
            "field(s). No configured risk thresholds were exceeded by the enabled "
            "rules. This does not mean that the patient has no disease or no clinical risk."
        )
        risk_factors.append(
            "No configured risk-factor rule was triggered by the entered values; "
            "review the displayed patient values and clinical context."
        )

    return {
        "risk_factors": risk_factors,
        "rules": rules,
        "concepts": concepts,
        "reasoning_summary": summary,
        "evaluated_fields": len(patient_data),
        "rules_triggered_count": len(rules),
    }
