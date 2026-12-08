import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "healthcare_patients.csv"
MODEL_PATH = ROOT / "models" / "risk_model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

st.set_page_config(page_title="Healthcare Risk Stratification", page_icon="🏥", layout="wide")

FEATURES = [
    "pregnancies", "glucose", "blood_pressure", "skin_thickness",
    "insulin", "bmi", "diabetes_pedigree", "age"
]

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

df = load_data()
model = load_model()
metrics = json.loads(METRICS_PATH.read_text())

st.title("🏥 Healthcare Risk Stratification App")
st.caption("Educational machine-learning demonstration using a synthetic diabetes dataset. Not a medical diagnostic or decision-support device.")

with st.sidebar:
    st.header("Navigation")
    page = st.radio("Choose a page", ["Dashboard", "Patient Risk Estimate", "About the Project"])

if page == "Dashboard":
    st.subheader("Patient population overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Patient records", f"{len(df):,}")
    c2.metric("Positive outcome records", f"{int(df.diabetes_outcome.sum()):,}")
    c3.metric("Outcome rate", f"{df.diabetes_outcome.mean():.1%}")
    c4.metric("Average age", f"{df.age.mean():.1f} years")

    left, right = st.columns(2)
    with left:
        counts = df["diabetes_outcome"].map({0:"Outcome 0",1:"Outcome 1"}).value_counts().rename_axis("Outcome").reset_index(name="Patients")
        fig = px.pie(counts, names="Outcome", values="Patients", title="Outcome distribution", hole=0.45)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.histogram(df, x="glucose", color="diabetes_outcome", nbins=30,
                           title="Glucose distribution by outcome",
                           labels={"diabetes_outcome":"Outcome"})
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Model evaluation")
    m1,m2,m3,m4 = st.columns(4)
    m1.metric("Accuracy", f"{metrics['accuracy']:.1%}")
    m2.metric("Precision", f"{metrics['precision']:.1%}")
    m3.metric("Recall", f"{metrics['recall']:.1%}")
    m4.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
    st.info("These scores are calculated on a held-out test split of simulated data. They do not represent clinical performance.")
    st.dataframe(df.head(10), use_container_width=True)

elif page == "Patient Risk Estimate":
    st.subheader("Enter example patient information")
    st.write("Enter values to receive a model-estimated probability for the simulated positive outcome.")
    with st.form("patient_form"):
        a,b,c = st.columns(3)
        with a:
            pregnancies = st.number_input("Pregnancies", 0, 20, 1)
            glucose = st.number_input("Glucose", 40.0, 250.0, 120.0)
            blood_pressure = st.number_input("Blood pressure", 20.0, 150.0, 72.0)
        with b:
            skin_thickness = st.number_input("Skin thickness", 0.0, 100.0, 25.0)
            insulin = st.number_input("Insulin", 0.0, 800.0, 85.0)
            bmi = st.number_input("BMI", 10.0, 80.0, 30.0)
        with c:
            diabetes_pedigree = st.number_input("Diabetes pedigree value", 0.0, 3.0, 0.5, step=0.01)
            age = st.number_input("Age", 18, 100, 35)
        submitted = st.form_submit_button("Estimate model probability", type="primary")

    if submitted:
        patient = pd.DataFrame([{
            "pregnancies":pregnancies, "glucose":glucose, "blood_pressure":blood_pressure,
            "skin_thickness":skin_thickness, "insulin":insulin, "bmi":bmi,
            "diabetes_pedigree":diabetes_pedigree, "age":age
        }], columns=FEATURES)
        probability = float(model.predict_proba(patient)[0,1])
        st.metric("Model-estimated positive-outcome probability", f"{probability:.1%}")
        st.progress(min(max(probability,0.0),1.0))
        if probability < 0.30:
            band = "Lower model-estimated probability"
        elif probability < 0.60:
            band = "Moderate model-estimated probability"
        else:
            band = "Higher model-estimated probability"
        st.subheader(band)
        st.warning("This is an educational estimate from a model trained on synthetic data. It must not be used for diagnosis, treatment, screening, or real patient triage.")

else:
    st.subheader("Project overview")
    st.markdown("""
    **Objective:** demonstrate a complete analytics workflow, from patient-style data exploration to a simple machine-learning probability estimate.

    **Technology stack**
    - Python, Pandas and NumPy for data handling
    - Scikit-learn for preprocessing, model training and evaluation
    - Streamlit for the interactive web app
    - Plotly for interactive charts

    **Workflow**
    1. Load and inspect the synthetic patient dataset.
    2. Impute missing numeric values using the training pipeline.
    3. Train a Random Forest classifier.
    4. Evaluate on a held-out test set.
    5. Display population summaries and an illustrative probability estimate.

    **Data note:** the included dataset is fully synthetic and generated for this portfolio demonstration. It is not real patient data and is not the Pima Indians Diabetes Dataset.
    """)
    st.json(metrics)
