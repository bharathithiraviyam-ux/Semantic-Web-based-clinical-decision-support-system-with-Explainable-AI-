# Semantic-Web-based-clinical-decision-support-system-with-Explainable-AI-
Clinical disease prediction using Machine Learning, Semantic Web and Explainable AI
# Semantic Web-Based Clinical Decision Support System with Explainable AI

## Project Overview
The Semantic Web-Based Clinical Decision Support System with Explainable AI is a web-based academic project that integrates Machine Learning, Semantic Web technology, and Explainable AI to support the prediction of Diabetes, Hypertension, and Heart Disease.

The system analyses patient health information and predicts possible disease combinations. It also provides individual disease probability estimates, SHAP-based explanations, semantic reasoning, and a knowledge graph.

## Project Objectives
- Predict possible combinations of Diabetes, Hypertension, and Heart Disease.
- Provide individual disease probability estimates.
- Explain machine learning predictions using SHAP.
- Represent clinical concepts and relationships using ontology.
- Generate RDF-based knowledge graphs.
- Provide health-related recommendations.

## Technologies Used
- Python
- Flask
- Scikit-learn
- Pandas
- Joblib
- RDFLib
- SHAP
- HTML and CSS

## Key Features
- Patient health information input.
- Multiclass disease-combination prediction.
- Individual disease probability calculation.
- SHAP-based feature explanations.
- Ontology-based semantic reasoning.
- RDF knowledge graph generation.
- Health recommendation system.

## Supported Disease Combinations
The model supports eight possible prediction classes:

1. No disease
2. Diabetes
3. Hypertension
4. Heart Disease
5. Diabetes and Hypertension
6. Diabetes and Heart Disease
7. Hypertension and Heart Disease
8. Diabetes, Hypertension and Heart Disease

## System Workflow
1. Patient enters health-related information.
2. The application processes the input data.
3. The trained machine learning model predicts a disease combination.
4. Individual disease probabilities are calculated.
5. SHAP provides explanations for the prediction.
6. Semantic reasoning identifies relevant clinical relationships.
7. The system displays recommendations and a knowledge graph.

## Project Structure
- `app.py` – Main Flask application.
- `semantic_engine.py` – Semantic reasoning.
- `explainability.py` – Prediction explanation.
- `ontology_engine.py` – Ontology processing.
- `recommendation_engine.py` – Recommendation generation.
- `shap_explanation.py` – SHAP-based explanations.
- `templates/` – HTML templates.
- `clinical_knowledge_graph.ttl` – RDF knowledge graph.

## Installation and Execution
1. Clone this repository.
2. Install the required Python packages using `requirements.txt`.
3. Obtain the trained model files using the instructions provided in this repository.
4. Run the Flask application using:

`python app.py`

5. Open the local application URL displayed in the terminal.

## Future Enhancements
- Improve prediction performance using larger and more diverse datasets.
- Expand the clinical ontology.
- Integrate real-time patient health records.
- Improve model validation and explainability.

## Disclaimer
This project is developed for academic and educational purposes only. It is not a medical diagnostic tool and should not replace professional medical advice.

## Author
**Bharathi.T**

Data Analytics Student

**Project:** Semantic Web-Based Clinical Decision Support System with Explainable AI

**GitHub:** https://github.com/bharathithiraviyam-ux

**LinkedIn:** https://www.linkedin.com/in/bharathi-thiraviyam-296962268
