
from shap_explanation import get_shap_explanation


def generate_explanation(
    prediction,
    probabilities,
    semantic_result,
    model_DI,
    model_HY,
    model_HT,
    patient_data
):
    semantic_result = semantic_result or {}
    probabilities = probabilities or {}
    patient_data = patient_data or {}

    risk_factors = semantic_result.get("risk_factors", [])
    rules = semantic_result.get("rules", [])
    concepts = semantic_result.get("concepts", [])

    # Semantic risk factors
    important_factors = []

    for factor in risk_factors:
        if isinstance(factor, dict):
            important_factors.append(
                factor.get("description", str(factor))
            )
        else:
            important_factors.append(str(factor))

    if not important_factors:
        important_factors.append(
            "No major rule-based risk factors were identified."
        )

    # Triggered clinical rules
    triggered_rules = []

    for rule in rules:
        if isinstance(rule, dict):
            triggered_rules.append({
                "rule": rule.get("rule", "Unknown Rule"),
                "description": rule.get("description", "")
            })
        else:
            triggered_rules.append({
                "rule": str(rule),
                "description": ""
            })

    # Human-readable probabilities
    probability_text = []

    for disease, probability in probabilities.items():
        try:
            probability_text.append(
                f"{disease}: {float(probability) * 100:.2f}%"
            )
        except (TypeError, ValueError):
            probability_text.append(
                f"{disease}: unavailable"
            )

    # SHAP explanations for the three disease outputs
    shap_explanations = {}

    models = {
        "Diabetes": model_DI,
        "Hypertension": model_HY,
        "Heart Disease": model_HT
    }

    for disease, model in models.items():
        try:
            shap_explanations[disease] = get_shap_explanation(
                model,
                patient_data,
                top_n=10
            )

            if not shap_explanations[disease]:
                print(
                    f"{disease} SHAP warning: "
                    "No feature contributions were returned."
                )

        except Exception as error:
            print(
                f"{disease} SHAP error: "
                f"{type(error).__name__}: {error}"
            )
            shap_explanations[disease] = []

    # General explanation
    explanation = (
        f"The machine learning model predicted '{prediction}'. "
        "The result should be interpreted alongside the reported "
        "probabilities, available SHAP feature contributions, "
        "patient characteristics, and triggered semantic rules. "
        "This output is decision support, not a confirmed diagnosis."
    )

    return {
        "prediction": prediction,
        "probabilities": probabilities,
        "probability_text": probability_text,
        "important_factors": important_factors,
        "triggered_rules": triggered_rules,
        "semantic_concepts": concepts,
        "shap_explanations": shap_explanations,
        "explanation": explanation
    }
