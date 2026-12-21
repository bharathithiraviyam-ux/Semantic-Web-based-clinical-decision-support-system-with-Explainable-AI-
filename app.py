from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib
import os
import traceback

from rdflib import Graph
from rdflib.namespace import RDF, RDFS

from semantic_engine import semantic_reasoning
from explainability import generate_explanation
from ontology_engine import create_patient_graph, CLINICAL

try:
    from recommendation_engine import generate_recommendations
except Exception:
    generate_recommendations = None


# ============================================================
# FLASK APPLICATION
# ============================================================

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ============================================================
# MODEL PATHS
# ============================================================

MODEL_PATHS = {
    "Clinical": os.path.join(BASE_DIR, "clinical_model.pkl"),
    "Hypertension": os.path.join(BASE_DIR, "hypertension_model.pkl"),
}

# These thresholds are retained for display/reference. The primary
# prediction now comes from the existing multiclass clinical model.
THRESHOLDS = {
    "Diabetes": 0.50,
    "Hypertension": 0.50,
    "Heart Disease": 0.25,
}


# ============================================================
# LOAD AVAILABLE MODELS
# ============================================================

clinical_model = None
hypertension_binary_model = None

try:
    print("\n========== LOADING CLINICAL MODELS ==========")

    if not os.path.isfile(MODEL_PATHS["Clinical"]):
        raise FileNotFoundError(
            f"Clinical model not found: {MODEL_PATHS['Clinical']}"
        )

    clinical_model = joblib.load(MODEL_PATHS["Clinical"])
    print("Clinical combination model loaded.")

    if os.path.isfile(MODEL_PATHS["Hypertension"]):
        try:
            hypertension_binary_model = joblib.load(MODEL_PATHS["Hypertension"])
            print("Separate hypertension model loaded.")
        except Exception:
            print("Separate hypertension model could not be loaded:")
            traceback.print_exc()
    else:
        print("Separate hypertension model not found; combined model will still be used.")

    print("=============================================\n")

except Exception:
    clinical_model = None
    hypertension_binary_model = None
    print("CLINICAL MODEL LOADING FAILED:")
    traceback.print_exc()


class DiseaseProbabilityAdapter:
    """Expose a binary disease-membership probability from the multiclass model.

    This adapter lets the existing explainability function request a disease-
    specific probability while keeping the original multiclass model intact.
    SHAP support depends on the explainer implementation in shap_explanation.py.
    """

    def __init__(self, base_model, disease_code):
        self.base_model = base_model
        self.disease_code = disease_code
        self.classes_ = [0, 1]
        if hasattr(base_model, "feature_names_in_"):
            self.feature_names_in_ = base_model.feature_names_in_

    def predict_proba(self, X):
        import numpy as np

        class_probabilities = self.base_model.predict_proba(X)
        class_names = list(self.base_model.classes_)
        positive_probability = np.zeros(class_probabilities.shape[0], dtype=float)

        for index, class_name in enumerate(class_names):
            tokens = str(class_name).split("_")
            if self.disease_code in tokens:
                positive_probability += class_probabilities[:, index]

        positive_probability = np.clip(positive_probability, 0.0, 1.0)
        return np.column_stack((1.0 - positive_probability, positive_probability))

    def predict(self, X):
        probabilities = self.predict_proba(X)[:, 1]
        return (probabilities >= 0.5).astype(int)


# Disease-specific probability views of the combined model.
# They do not create or pretend that separate disease model files exist.
model_DI = DiseaseProbabilityAdapter(clinical_model, "DI") if clinical_model is not None else None
model_HY = DiseaseProbabilityAdapter(clinical_model, "HY") if clinical_model is not None else None
model_HT = DiseaseProbabilityAdapter(clinical_model, "HT") if clinical_model is not None else None


# ============================================================
# DISEASE COMBINATION
# ============================================================

def get_disease_combination(
    diabetes,
    hypertension,
    heart_disease
):

    if (
        diabetes == 1
        and hypertension == 1
        and heart_disease == 1
    ):
        return "DI_HT_HY"

    if diabetes == 1 and hypertension == 1:
        return "DI_HY"

    if diabetes == 1 and heart_disease == 1:
        return "DI_HT"

    if hypertension == 1 and heart_disease == 1:
        return "HT_HY"

    if diabetes == 1:
        return "DI"

    if hypertension == 1:
        return "HY"

    if heart_disease == 1:
        return "HT"

    return "N"


# ============================================================
# DISEASE STATUS
# ============================================================

def create_disease_status(
    diabetes,
    hypertension,
    heart_disease
):

    return {

        "Diabetes":
            "Positive"
            if diabetes == 1
            else "Negative",

        "Hypertension":
            "Positive"
            if hypertension == 1
            else "Negative",

        "Heart Disease":
            "Positive"
            if heart_disease == 1
            else "Negative",
    }


# ============================================================
# FALLBACK RECOMMENDATIONS
# ============================================================

def create_fallback_recommendations(
    prediction,
    patient_data
):

    recommendations = []

    # --------------------------------------------------------
    # Diabetes
    # --------------------------------------------------------

    if (
        prediction in [
            "DI",
            "DI_HY",
            "DI_HT",
            "DI_HT_HY"
        ]

        or patient_data.get(
            "HbA1c_level",
            0
        ) >= 6.5

        or patient_data.get(
            "glucose",
            0
        ) >= 126
    ):

        recommendations.append(
            "Monitor blood glucose and HbA1c regularly."
        )

        recommendations.append(
            "Discuss elevated glucose or HbA1c values "
            "with a qualified healthcare professional."
        )

    # --------------------------------------------------------
    # Hypertension
    # --------------------------------------------------------

    if (
        prediction in [
            "HY",
            "DI_HY",
            "HT_HY",
            "DI_HT_HY"
        ]

        or patient_data.get(
            "systolic_bp",
            0
        ) >= 140

        or patient_data.get(
            "diastolic_bp",
            0
        ) >= 90
    ):

        recommendations.append(
            "Monitor blood pressure regularly."
        )

        recommendations.append(
            "Discuss persistently elevated blood pressure "
            "with a qualified healthcare professional."
        )

    # --------------------------------------------------------
    # Cardiovascular risk
    # --------------------------------------------------------

    if (
        prediction in [
            "HT",
            "DI_HT",
            "HT_HY",
            "DI_HT_HY"
        ]

        or patient_data.get(
            "cholesterol",
            0
        ) >= 200

        or patient_data.get(
            "ldl",
            0
        ) >= 130

        or patient_data.get(
            "hdl",
            100
        ) < 40
    ):

        recommendations.append(
            "Consider cardiovascular risk assessment "
            "and lipid monitoring."
        )

    # --------------------------------------------------------
    # BMI
    # --------------------------------------------------------

    if patient_data.get(
        "bmi",
        0
    ) >= 30:

        recommendations.append(
            "Consider gradual weight-management strategies "
            "and appropriate physical activity."
        )

    # --------------------------------------------------------
    # Physical activity
    # --------------------------------------------------------

    if (
        str(
            patient_data.get(
                "physical_activity",
                ""
            )
        ).lower()
        == "low"
    ):

        recommendations.append(
            "Increase physical activity gradually "
            "if medically appropriate."
        )

    # --------------------------------------------------------
    # Smoking
    # --------------------------------------------------------

    if (
        str(
            patient_data.get(
                "smoking",
                ""
            )
        ).lower()
        == "current"
    ):

        recommendations.append(
            "Smoking cessation support may help reduce "
            "cardiovascular risk."
        )

    # --------------------------------------------------------
    # General
    # --------------------------------------------------------

    if not recommendations:

        recommendations.append(
            "Continue regular health monitoring and discuss "
            "relevant findings with a healthcare professional."
        )

    return recommendations
# ============================================================
# NORMALIZE RECOMMENDATIONS
# ============================================================

def normalize_recommendations(
    prediction,
    patient_data,
    semantic_result=None
):

    recommendations = []

    if generate_recommendations is not None:

        try:

            recommendations = generate_recommendations(
                prediction,
                patient_data,
                semantic_result or {}
            )

        except Exception as e:

            print("\nRecommendation engine error:")
            print(e)

            recommendations = []

    if isinstance(
        recommendations,
        dict
    ):

        converted = []

        for key, value in recommendations.items():

            if isinstance(
                value,
                list
            ):

                for item in value:

                    converted.append(
                        str(item)
                    )

            else:

                converted.append(
                    str(value)
                )

        recommendations = converted

    elif isinstance(
        recommendations,
        str
    ):

        recommendations = [
            recommendations
        ]

    elif recommendations is None:

        recommendations = []

    elif not isinstance(
        recommendations,
        list
    ):

        try:

            recommendations = list(
                recommendations
            )

        except Exception:

            recommendations = []

    recommendations = [

        str(item)

        for item in recommendations

        if (
            item is not None
            and str(item).strip() != ""
        )
    ]

    if not recommendations:

        recommendations = create_fallback_recommendations(
            prediction,
            patient_data
        )

    return recommendations


# ============================================================
# COLLECT PATIENT DATA
# ============================================================

def collect_patient_data():

    data = {

        "gender":
            request.form["gender"],

        "smoking":
            request.form["smoking"],

        "age":
            float(
                request.form["age"]
            ),

        "bmi":
            float(
                request.form["bmi"]
            ),

        "HbA1c_level":
            float(
                request.form["HbA1c_level"]
            ),

        "glucose":
            float(
                request.form["glucose"]
            ),

        "cholesterol":
            float(
                request.form["cholesterol"]
            ),

        "sleep_hours":
            float(
                request.form["sleep_hours"]
            ),

        "triglycerides":
            float(
                request.form["triglycerides"]
            ),

        "physical_activity":
            request.form["physical_activity"],

        "family_history":
            request.form["family_history"],

        "stress_level":
            request.form["stress_level"],

        "low_hdl_cholesterol":
            request.form["low_hdl_cholesterol"],

        "high_ldl_cholesterol":
            request.form["high_ldl_cholesterol"],

        "blood_pressure":
            float(
                request.form["blood_pressure"]
            ),

        "high_blood_pressure":
            request.form["high_blood_pressure"],

        "sugar_consumption":
            request.form["sugar_consumption"],

        "crp_level":
            float(
                request.form["crp_level"]
            ),

        "homocysteine_level":
            float(
                request.form["homocysteine_level"]
            ),

        "systolic_bp":
            float(
                request.form["systolic_bp"]
            ),

        "diastolic_bp":
            float(
                request.form["diastolic_bp"]
            ),

        "alcohol_intake":
            float(
                request.form["alcohol_intake"]
            ),

        "salt_intake":
            float(
                request.form["salt_intake"]
            ),

        "heart_rate":
            float(
                request.form["heart_rate"]
            ),

        "hdl":
            float(
                request.form["hdl"]
            ),

        "ldl":
            float(
                request.form["ldl"]
            ),

        "education_level":
            request.form["education_level"],

        "employment_status":
            request.form["employment_status"],
    }

    return data


# ============================================================
# CLINICAL REFERENCE INFORMATION
# ============================================================

def create_clinical_reference_data(
    patient_data
):

    return {

        "HbA1c_level": {

            "value":
                patient_data.get(
                    "HbA1c_level"
                ),

            "reference":
                "< 5.7% normal; "
                "5.7–6.4% elevated; "
                "≥ 6.5% diabetes threshold",

            "note":
                "Use clinical evaluation for interpretation."
        },

        "glucose": {

            "value":
                patient_data.get(
                    "glucose"
                ),

            "reference":
                "< 100 mg/dL fasting reference; "
                "100–125 elevated; "
                "≥ 126 diabetes threshold",

            "note":
                "Interpretation depends on testing conditions."
        },

        "bmi": {

            "value":
                patient_data.get(
                    "bmi"
                ),

            "reference":
                "18.5–24.9 generally considered healthy range",

            "note":
                "BMI is a screening measure."
        },

        "systolic_bp": {

            "value":
                patient_data.get(
                    "systolic_bp"
                ),

            "reference":
                "< 120 mmHg normal reference",

            "note":
                "Repeated measurements are important."
        },

        "diastolic_bp": {

            "value":
                patient_data.get(
                    "diastolic_bp"
                ),

            "reference":
                "< 80 mmHg normal reference",

            "note":
                "Repeated measurements are important."
        },

        "cholesterol": {

            "value":
                patient_data.get(
                    "cholesterol"
                ),

            "reference":
                "< 200 mg/dL desirable",

            "note":
                "Clinical interpretation depends on overall cardiovascular risk."
        },

        "triglycerides": {

            "value":
                patient_data.get(
                    "triglycerides"
                ),

            "reference":
                "< 150 mg/dL",

            "note":
                "Fasting status can affect interpretation."
        },

        "hdl": {

            "value":
                patient_data.get(
                    "hdl"
                ),

            "reference":
                "≥ 40 mg/dL is commonly used as a lower reference",

            "note":
                "Reference can vary by context."
        },

        "ldl": {

            "value":
                patient_data.get(
                    "ldl"
                ),

            "reference":
                "< 100 mg/dL generally desirable",

            "note":
                "Targets vary according to cardiovascular risk."
        },

        "heart_rate": {

            "value":
                patient_data.get(
                    "heart_rate"
                ),

            "reference":
                "About 60–100 bpm is a common resting reference",

            "note":
                "Activity and other factors affect heart rate."
        },
    }


# ============================================================
# MAIN PREDICTION
# ============================================================

def predict_patient(patient_data):

    if clinical_model is None:
        raise RuntimeError(
            "The clinical_model.pkl file could not be loaded. "
            "Check the VS Code terminal for the model-loading traceback."
        )

    patient_df = pd.DataFrame([patient_data])
    print("\n==============================================")
    print("PATIENT INPUT")
    print(patient_df.to_string())
    print("==============================================")

    # Match the feature order used when the combined model was trained.
    if hasattr(clinical_model, "feature_names_in_"):
        expected_columns = list(clinical_model.feature_names_in_)
        missing_columns = [c for c in expected_columns if c not in patient_df.columns]
        if missing_columns:
            raise RuntimeError(
                "Missing input columns required by clinical_model.pkl: "
                + str(missing_columns)
            )
        patient_df = patient_df[expected_columns]

    # The existing clinical model predicts disease-combination labels such as
    # DI, HY, HT, DI_HY, DI_HT, HT_HY, DI_HT_HY, and N.
    class_probabilities = clinical_model.predict_proba(patient_df)[0]
    class_names = [str(c) for c in clinical_model.classes_]
    class_probability_map = {
        name: float(probability)
        for name, probability in zip(class_names, class_probabilities)
    }
    prediction = str(clinical_model.predict(patient_df)[0])
    predicted_tokens = set(prediction.split("_"))

    # Marginal probabilities are sums of multiclass probabilities for labels
    # containing each disease. They are not separate independently trained models.
    di_probability = sum(
        probability for label, probability in class_probability_map.items()
        if "DI" in label.split("_")
    )
    hy_probability = sum(
        probability for label, probability in class_probability_map.items()
        if "HY" in label.split("_")
    )
    ht_probability = sum(
        probability for label, probability in class_probability_map.items()
        if "HT" in label.split("_")
    )

    diabetes = int("DI" in predicted_tokens)
    hypertension = int("HY" in predicted_tokens)
    heart_disease = int("HT" in predicted_tokens)
    disease_status = create_disease_status(diabetes, hypertension, heart_disease)

    probabilities = {
        "Diabetes": float(di_probability),
        "Hypertension": float(hy_probability),
        "Heart Disease": float(ht_probability),
    }

    print("\n========== MODEL OUTPUT ==========")
    print("Predicted combination:", prediction)
    print("Diabetes membership probability:", f"{di_probability:.2%}")
    print("Hypertension membership probability:", f"{hy_probability:.2%}")
    print("Heart disease membership probability:", f"{ht_probability:.2%}")
    print("Class probabilities:", class_probability_map)
    print("==================================")

    # Semantic reasoning
    try:
        semantic_result = semantic_reasoning(patient_data, prediction)
        if not isinstance(semantic_result, dict):
            semantic_result = {"risk_factors": [], "rules": [], "concepts": []}
    except Exception:
        print("\nSemantic reasoning error:")
        traceback.print_exc()
        semantic_result = {"risk_factors": [], "rules": [], "concepts": []}

    # Explainability: use disease-specific probability adapters around the
    # multiclass model. The existing SHAP helper may still report a graceful
    # fallback if it requires a native tree model rather than a predict_proba API.
    try:
        explanation = generate_explanation(
            prediction,
            probabilities,
            semantic_result,
            model_DI,
            model_HY,
            model_HT,
            patient_data,
        )
        if not isinstance(explanation, dict):
            explanation = {
                "prediction": prediction,
                "probabilities": probabilities,
                "important_factors": semantic_result.get("risk_factors", []),
                "triggered_rules": semantic_result.get("rules", []),
                "semantic_concepts": semantic_result.get("concepts", []),
                "shap_explanations": {},
                "explanation": str(explanation),
            }
    except Exception:
        print("\nExplainability/SHAP error:")
        traceback.print_exc()
        explanation = {
            "prediction": prediction,
            "probabilities": probabilities,
            "important_factors": semantic_result.get("risk_factors", []),
            "triggered_rules": semantic_result.get("rules", []),
            "semantic_concepts": semantic_result.get("concepts", []),
            "shap_explanations": {},
            "explanation": (
                "Prediction was generated, but the detailed SHAP explanation "
                "could not be generated. See the VS Code terminal for details."
            ),
        }

    recommendations = normalize_recommendations(
        prediction,
        patient_data,
        semantic_result
    )

    graph_error = None
    try:
        graph = create_patient_graph(patient_data, prediction, semantic_result)
        graph_path = os.path.join(BASE_DIR, "clinical_knowledge_graph.ttl")
        graph.serialize(destination=graph_path, format="turtle")
        print("Knowledge graph saved:", graph_path)
        print("RDF triple count:", len(graph))
    except Exception as e:
        graph_error = str(e)
        print("\nKnowledge graph error:")
        traceback.print_exc()

    return {
        "prediction": prediction,
        "disease_status": disease_status,
        "probabilities": probabilities,
        "diabetes_probability": float(di_probability),
        "hypertension_probability": float(hy_probability),
        "heart_disease_probability": float(ht_probability),
        "diabetes": diabetes,
        "hypertension": hypertension,
        "heart_disease": heart_disease,
        "class_probabilities": class_probability_map,
        "semantic": semantic_result,
        "explanation": explanation,
        "recommendations": recommendations,
        "patient_data": patient_data,
        "clinical_reference_data": create_clinical_reference_data(patient_data),
        "thresholds": THRESHOLDS,
        "graph_error": graph_error,
    }
# ============================================================
# KNOWLEDGE GRAPH HELPERS
# ============================================================

def get_local_name(value):

    text = str(value)

    if "#" in text:

        return text.rsplit(
            "#",
            1
        )[-1]

    if "/" in text:

        return text.rstrip(
            "/"
        ).rsplit(
            "/",
            1
        )[-1]

    return text


def get_node_label(
    graph,
    node
):

    label = graph.value(
        node,
        RDFS.label
    )

    if label is not None:

        return str(label)

    return get_local_name(
        node
    )


def get_node_type(
    graph,
    node
):

    node_types = set(
        graph.objects(
            node,
            RDF.type
        )
    )

    if CLINICAL.Patient in node_types:

        return "patient"

    if CLINICAL.DiseaseCombination in node_types:

        return "disease"

    if CLINICAL.RiskFactor in node_types:

        return "risk"

    if CLINICAL.ClinicalRule in node_types:

        return "rule"

    if CLINICAL.SemanticConcept in node_types:

        return "concept"

    return "other"


def build_knowledge_graph_view(
    graph
):

    patient = CLINICAL.Patient1

    nodes = []

    edges = []

    node_ids = set()


    # ========================================================
    # Add patient
    # ========================================================

    nodes.append({

        "id":
            str(patient),

        "label":
            "Patient1",

        "type":
            "patient",
    })

    node_ids.add(
        str(patient)
    )


    # ========================================================
    # Main semantic relationships
    # ========================================================

    allowed_predicates = {

        CLINICAL.predictedCondition:
            "predicted condition",

        CLINICAL.hasRiskFactor:
            "has risk factor",

        CLINICAL.triggeredRule:
            "triggered rule",

        CLINICAL.hasSemanticConcept:
            "has semantic concept",
    }

    for predicate, relation_label in allowed_predicates.items():

        for obj in graph.objects(
            patient,
            predicate
        ):

            object_id = str(obj)

            if object_id not in node_ids:

                nodes.append({

                    "id":
                        object_id,

                    "label":
                        get_node_label(
                            graph,
                            obj
                        ),

                    "type":
                        get_node_type(
                            graph,
                            obj
                        ),
                })

                node_ids.add(
                    object_id
                )

            edges.append({

                "from":
                    str(patient),

                "to":
                    object_id,

                "label":
                    relation_label,
            })


    # ========================================================
    # Return graph data
    # ========================================================

    return {

        "nodes":
            nodes,

        "edges":
            edges,
    }
# ========================================================
# Triple table
# ========================================================

    triple_rows = []

    for subject, predicate, object_value in graph:

        triple_rows.append({

            "subject":
                get_local_name(
                    subject
                ),

            "predicate":
                get_local_name(
                    predicate
                ),

            "object":
                get_local_name(
                    object_value
                ),
        })


    triple_rows = sorted(

        triple_rows,

        key=lambda row: (

            row["subject"],

            row["predicate"],

            row["object"]
        )
    )


    # ========================================================
    # Patient attributes
    # ========================================================

    patient_attributes = []

    semantic_predicates = set(
        allowed_predicates.keys()
    )

    for predicate, object_value in graph.predicate_objects(
        patient
    ):

        if predicate == RDF.type:

            continue

        if predicate in semantic_predicates:

            continue

        patient_attributes.append({

            "attribute":
                get_local_name(
                    predicate
                ),

            "value":
                str(object_value),
        })


    patient_attributes = sorted(

        patient_attributes,

        key=lambda row:
            row["attribute"]
    )


    # ========================================================
    # Counts
    # ========================================================

    counts = {

        "nodes":
            len(nodes),

        "relationships":
            len(edges),

        "risk_factors":
            len([
                node
                for node in nodes
                if node["type"] == "risk"
            ]),

        "rules":
            len([
                node
                for node in nodes
                if node["type"] == "rule"
            ]),

        "concepts":
            len([
                node
                for node in nodes
                if node["type"] == "concept"
            ]),

        "diseases":
            len([
                node
                for node in nodes
                if node["type"] == "disease"
            ]),
    }


    # ========================================================
    # Prediction
    # ========================================================

    prediction = None

    for edge in edges:

        if edge["label"] == "predicted condition":

            prediction = next(

                (

                    node["label"]

                    for node in nodes

                    if node["id"]
                    == edge["target"]
                ),

                None
            )

            break


    return {

        "nodes":
            nodes,

        "edges":
            edges,

        "triple_rows":
            triple_rows,

        "patient_attributes":
            patient_attributes,

        "counts":
            counts,

        "prediction":
            prediction,
    }


# ============================================================
# HOME
# ============================================================

@app.route(
    "/",
    methods=["GET", "POST"]
)
def home():

    result = None

    recommendation = []

    error = None

    if request.method == "POST":

        try:

            patient_data = (
                collect_patient_data()
            )

            result = predict_patient(
                patient_data
            )

            recommendation = result.get(
                "recommendations",
                []
            )

        except Exception as e:

            error = str(e)

            print(
                "\n=============================================="
            )

            print(
                "ERROR DURING PREDICTION"
            )

            print(
                "=============================================="
            )

            traceback.print_exc()


    return render_template(

        "index.html",

        result=result,

        recommendation=recommendation,

        error=error
    )


# ============================================================
# API
# ============================================================

@app.route(
    "/predict",
    methods=["POST"]
)
def predict_api():

    try:

        patient_data = request.get_json()

        if not patient_data:

            return jsonify({

                "success":
                    False,

                "error":
                    "No patient data received."
            }), 400


        result = predict_patient(
            patient_data
        )


        return jsonify({

            "success":
                True,

            "result":
                result
        })


    except Exception as e:

        traceback.print_exc()

        return jsonify({

            "success":
                False,            "error":
                str(e)
        }), 500


# ============================================================
# KNOWLEDGE GRAPH PAGE
# ============================================================


@app.route("/knowledge-graph", methods=["GET"])
def knowledge_graph():
    from rdflib import Graph, URIRef, Literal

    graph_path = os.path.join(
        BASE_DIR,
        "clinical_knowledge_graph.ttl"
    )

    graph_exists = os.path.exists(graph_path)
    graph_error = None
    graph_nodes = []
    graph_edges = []
    triple_rows = []
    patient_attributes = []
    graph_counts = {"nodes": 0, "relationships": 0}

    if graph_exists:
        try:
            rdf_graph = Graph()
            rdf_graph.parse(graph_path, format="turtle")

            node_map = {}

            def get_label(term):
                text = str(term)
                if isinstance(term, URIRef):
                    return text.rsplit("#", 1)[-1].rsplit("/", 1)[-1]
                return text

            def classify_node(label):
                value = label.lower()

                if "patient" in value:
                    return "patient"
                if any(word in value for word in (
                    "diabetes", "hypertension", "heartdisease",
                    "heart_disease", "disease"
                )):
                    return "disease"
                if "rule" in value:
                    return "rule"
                if any(word in value for word in (
                    "risk", "glucose", "cholesterol", "bloodpressure",
                    "blood_pressure", "bmi", "smoking"
                )):
                    return "risk"
                if any(word in value for word in (
                    "concept", "clinical", "ontology"
                )):
                    return "concept"
                return "other"

            for subject, predicate, obj in rdf_graph:
                subject_id = str(subject)
                object_id = str(obj)

                subject_label = get_label(subject)
                predicate_label = get_label(predicate)
                object_label = get_label(obj)

                if subject_id not in node_map:
                    node_map[subject_id] = {
                        "id": subject_id,
                        "label": subject_label,
                        "type": classify_node(subject_label)
                    }

                # Include URI objects as graph nodes.
                if isinstance(obj, URIRef) and object_id not in node_map:
                    node_map[object_id] = {
                        "id": object_id,
                        "label": object_label,
                        "type": classify_node(object_label)
                    }

                # Literal values are represented in the triple table.
                triple_rows.append({
                    "subject": subject_label,
                    "predicate": predicate_label,
                    "object": object_label
                })

                if isinstance(obj, URIRef):
                    graph_edges.append({
                        "source": subject_id,
                        "target": object_id,
                        "label": predicate_label
                    })

                if isinstance(obj, Literal):
                    patient_attributes.append({
                        "attribute": predicate_label,
                        "value": str(obj)
                    })

            graph_nodes = list(node_map.values())
            graph_counts = {
                "nodes": len(graph_nodes),
                "relationships": len(graph_edges)
            }

        except Exception as exc:
            graph_error = str(exc)

    return render_template(
        "knowledge_graph.html",
        graph_exists=graph_exists,
        graph_error=graph_error,
        graph_nodes=graph_nodes,
        graph_edges=graph_edges,
        graph_counts=graph_counts,
        triple_rows=triple_rows,
        patient_attributes=patient_attributes
    )



    # ========================================================
    # Load actual RDF graph
    # ========================================================

    if graph_exists:

        try:

            graph = Graph()

            graph.parse(

                graph_path,

                format="turtle"
            )


            graph_data = build_knowledge_graph_view(
                graph
            )


            graph_nodes = graph_data[
                "nodes"
            ]

            graph_edges = graph_data[
                "edges"
            ]

            triple_rows = graph_data[
                "triple_rows"
            ]

            patient_attributes = graph_data[
                "patient_attributes"
            ]

            graph_counts = graph_data[
                "counts"
            ]

            prediction = graph_data[
                "prediction"
            ]


            last_updated = os.path.getmtime(
                graph_path
            )


        except Exception as e:

            graph_error = str(e)

            print(
                "\nKnowledge graph page error:"
            )

            traceback.print_exc()


    return render_template(

        "knowledge_graph.html",

        graph_exists=
            graph_exists,

        graph_error=
            graph_error,

        graph_nodes=
            graph_nodes,

        graph_edges=
            graph_edges,

        triple_rows=
            triple_rows,

        patient_attributes=
            patient_attributes,

        graph_counts=
            graph_counts,

        prediction=
            prediction,

        last_updated=
            last_updated
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    print("\n")

    print(
        "===================================================="
    )

    print(
        " SEMANTIC WEB BASED CLINICAL DECISION SUPPORT"
    )

    print(
        " WITH EXPLAINABLE AI"
    )

    print(
        "===================================================="
    )

    print(
        " Server starting..."
    )

    print(
        " Open: http://127.0.0.1:5000"
    )

    print(
        "===================================================="
    )

    print("\n")

    app.run(
        debug=True
    )