
import numpy as np
import pandas as pd
import shap
from scipy import sparse


def get_shap_explanation(model, patient_data, top_n=10):
    if model is None:
        raise ValueError("The requested disease model is not loaded.")

    # Unwrap DiseaseProbabilityAdapter, if present.
    pipeline = getattr(model, "base_model", model)

    if not hasattr(pipeline, "named_steps"):
        raise TypeError(
            f"Expected a sklearn Pipeline; received {type(pipeline).__name__}."
        )

    if "preprocessor" not in pipeline.named_steps:
        raise ValueError("The pipeline has no 'preprocessor' step.")

    if "classifier" not in pipeline.named_steps:
        raise ValueError("The pipeline has no 'classifier' step.")

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    # Preserve the training feature order when available.
    expected_features = getattr(
        model,
        "feature_names_in_",
        getattr(pipeline, "feature_names_in_", None)
    )

    patient_df = pd.DataFrame([patient_data])

    if expected_features is not None:
        missing = [
            feature for feature in expected_features
            if feature not in patient_df.columns
        ]

        if missing:
            raise ValueError(
                "Patient input is missing required features: "
                + ", ".join(missing)
            )

        patient_df = patient_df[list(expected_features)]

    # Apply the original fitted preprocessing.
    X_patient = preprocessor.transform(patient_df)
    feature_names = np.asarray(
        preprocessor.get_feature_names_out(),
        dtype=str
    )

    # Random forests and TreeExplainer may need a dense matrix.
    if sparse.issparse(X_patient):
        X_patient = X_patient.toarray()

    explainer = shap.TreeExplainer(classifier)
    shap_values = explainer.shap_values(X_patient)

    classes = list(classifier.classes_)
    disease_code = getattr(model, "disease_code", None)

    # A combination such as DI_HT contains both DI and HT.
    if disease_code is not None and all(
        isinstance(label, str) for label in classes
    ):
        target_indices = [
            index
            for index, label in enumerate(classes)
            if disease_code in label.split("_")
        ]
    elif len(classes) == 2:
        # For an ordinary binary classifier, explain the positive class.
        target_indices = [1]
    else:
        raise ValueError(
            "Cannot identify the target disease output. "
            f"Disease code: {disease_code!r}; classes: {classes}"
        )

    if not target_indices:
        raise ValueError(
            f"No classifier output contains disease code {disease_code!r}. "
            f"Available classes: {classes}"
        )

    # Handle both legacy list output and newer NumPy-array output.
    if isinstance(shap_values, list):
        if max(target_indices) >= len(shap_values):
            raise ValueError(
                "SHAP output count does not match classifier classes."
            )

        selected = [
            np.asarray(shap_values[index])[0].reshape(-1)
            for index in target_indices
        ]
        values = np.sum(np.stack(selected, axis=0), axis=0)

    else:
        array = np.asarray(shap_values)

        if array.ndim == 3:
            # Common layout: (samples, features, classes)
            if (
                array.shape[1] == len(feature_names)
                and array.shape[2] == len(classes)
            ):
                values = array[0][:, target_indices].sum(axis=1)

            # Alternative layout: (samples, classes, features)
            elif (
                array.shape[1] == len(classes)
                and array.shape[2] == len(feature_names)
            ):
                values = array[0][target_indices, :].sum(axis=0)

            else:
                raise ValueError(
                    "Unexpected SHAP array shape "
                    f"{array.shape}; feature count={len(feature_names)}, "
                    f"class count={len(classes)}."
                )

        elif array.ndim == 2:
            # A single-output explanation, such as a binary positive-class
            # explanation returned as (samples, features).
            if array.shape[1] != len(feature_names):
                raise ValueError(
                    f"SHAP feature count {array.shape[1]} does not match "
                    f"transformed feature count {len(feature_names)}."
                )

            if len(classes) > 2:
                raise ValueError(
                    "SHAP returned one output for a multiclass model; "
                    "the disease-specific output cannot be identified."
                )

            values = array[0]

        else:
            raise ValueError(
                f"Unexpected SHAP output dimensions: {array.shape}"
            )

    values = np.asarray(values, dtype=float).reshape(-1)

    if len(values) != len(feature_names):
        raise ValueError(
            f"SHAP produced {len(values)} contributions for "
            f"{len(feature_names)} transformed features."
        )

    if not np.all(np.isfinite(values)):
        raise ValueError("SHAP produced non-finite contribution values.")

    result_df = pd.DataFrame({
        "feature": feature_names,
        "shap_value": values
    })

    result_df["importance"] = result_df["shap_value"].abs()
    result_df = result_df.sort_values(
        "importance", ascending=False
    ).head(max(1, int(top_n)))

    results = []

    for _, row in result_df.iterrows():
        feature = str(row["feature"])
        feature = feature.replace("num__", "").replace("cat__", "")
        feature = feature.replace("_", " ")

        shap_value = float(row["shap_value"])

        results.append({
            "feature": feature,
            "shap_value": round(shap_value, 6),
            "importance": round(abs(shap_value), 6),
            "direction": (
                "increases" if shap_value > 0
                else "decreases" if shap_value < 0
                else "no change"
            )
        })

    return results
