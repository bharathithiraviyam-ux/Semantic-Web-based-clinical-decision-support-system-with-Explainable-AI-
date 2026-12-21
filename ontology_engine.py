from rdflib import Graph, Namespace, Literal
from rdflib.namespace import RDF, RDFS, XSD


CLINICAL = Namespace("http://example.org/clinical-cdss#")


def create_patient_graph(patient_data, prediction, semantic_result):

    graph = Graph()
    graph.bind("clinical", CLINICAL)

    # -----------------------------
    # ONTOLOGY CLASSES
    # -----------------------------

    classes = [
        "Patient",
        "DiseaseCombination",
        "RiskFactor",
        "ClinicalRule",
        "SemanticConcept"
    ]

    for class_name in classes:
        graph.add(
            (
                CLINICAL[class_name],
                RDF.type,
                RDFS.Class
            )
        )

    # -----------------------------
    # PATIENT
    # -----------------------------

    patient = CLINICAL.Patient1

    graph.add(
        (
            patient,
            RDF.type,
            CLINICAL.Patient
        )
    )

    # -----------------------------
    # NUMERIC ATTRIBUTES
    # -----------------------------

    numeric_attributes = [
        "age",
        "bmi",
        "HbA1c_level",
        "glucose",
        "cholesterol",
        "sleep_hours",
        "triglycerides",
        "crp_level",
        "homocysteine_level",
        "systolic_bp",
        "diastolic_bp",
        "alcohol_intake",
        "salt_intake",
        "heart_rate",
        "hdl",
        "ldl"
    ]

    for attribute in numeric_attributes:

        if attribute in patient_data:

            value = patient_data[attribute]

            try:
                value = float(value)

                graph.add(
                    (
                        patient,
                        CLINICAL[attribute],
                        Literal(value, datatype=XSD.float)
                    )
                )

            except (ValueError, TypeError):
                pass

    # -----------------------------
    # CATEGORICAL ATTRIBUTES
    # -----------------------------

    categorical_attributes = [
        "gender",
        "smoking",
        "physical_activity",
        "family_history",
        "stress_level",
        "low_hdl_cholesterol",
        "high_ldl_cholesterol",
        "high_blood_pressure",
        "sugar_consumption",
        "education_level",
        "employment_status"
    ]

    for attribute in categorical_attributes:

        if attribute in patient_data:

            value = patient_data[attribute]

            graph.add(
                (
                    patient,
                    CLINICAL[attribute],
                    Literal(str(value))
                )
            )

    # -----------------------------
    # PREDICTED CONDITION
    # -----------------------------

    disease = CLINICAL[str(prediction)]

    graph.add(
        (
            disease,
            RDF.type,
            CLINICAL.DiseaseCombination
        )
    )

    graph.add(
        (
            patient,
            CLINICAL.predictedCondition,
            disease
        )
    )

    # -----------------------------
    # SEMANTIC RISK FACTORS
    # -----------------------------

    risk_factors = semantic_result.get(
        "risk_factors",
        []
    )

    for index, factor in enumerate(risk_factors):

        risk_uri = CLINICAL[
            f"RiskFactor_{index + 1}"
        ]

        graph.add(
            (
                risk_uri,
                RDF.type,
                CLINICAL.RiskFactor
            )
        )

        graph.add(
            (
                risk_uri,
                RDFS.label,
                Literal(str(factor))
            )
        )

        graph.add(
            (
                patient,
                CLINICAL.hasRiskFactor,
                risk_uri
            )
        )

    # -----------------------------
    # CLINICAL RULES
    # -----------------------------

    rules = semantic_result.get(
        "rules",
        []
    )

    for index, rule in enumerate(rules):

        rule_uri = CLINICAL[
            f"Rule_{index + 1}"
        ]

        graph.add(
            (
                rule_uri,
                RDF.type,
                CLINICAL.ClinicalRule
            )
        )

        if isinstance(rule, dict):

            rule_name = rule.get(
                "rule",
                f"RULE_{index + 1}"
            )

            description = rule.get(
                "description",
                ""
            )

            graph.add(
                (
                    rule_uri,
                    RDFS.label,
                    Literal(str(rule_name))
                )
            )

            graph.add(
                (
                    rule_uri,
                    CLINICAL.description,
                    Literal(str(description))
                )
            )

        else:

            graph.add(
                (
                    rule_uri,
                    RDFS.label,
                    Literal(str(rule))
                )
            )

        graph.add(
            (
                patient,
                CLINICAL.triggeredRule,
                rule_uri
            )
        )

    # -----------------------------
    # SEMANTIC CONCEPTS
    # -----------------------------

    concepts = semantic_result.get(
        "concepts",
        []
    )

    for concept in concepts:

        concept_uri = CLINICAL[str(concept)]

        graph.add(
            (
                concept_uri,
                RDF.type,
                CLINICAL.SemanticConcept
            )
        )

        graph.add(
            (
                patient,
                CLINICAL.hasSemanticConcept,
                concept_uri
            )
        )

    return graph


def save_graph(
    graph,
    filename="clinical_knowledge_graph.ttl"
):

    graph.serialize(
        destination=filename,
        format="turtle"
    )

    return filename