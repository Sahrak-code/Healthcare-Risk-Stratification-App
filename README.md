# Healthcare Risk Stratification App

An educational end-to-end machine-learning portfolio project demonstrating patient-style data exploration, preprocessing, classification, evaluation, and an interactive Streamlit dashboard.

> **Important:** The included dataset is synthetic and generated for this demonstration. The model output is not a medical diagnosis, validated clinical risk score, or tool for screening, treatment, or real-world patient triage.

## Features
- Synthetic patient dataset with 1,500 records
- Missing-value inspection and median imputation
- Exploratory data analysis using Pandas
- Random Forest classification pipeline using Scikit-learn
- Held-out test evaluation
- Streamlit dashboard with population summaries and charts
- Interactive form for an illustrative model probability estimate

## Tech stack
Python, Pandas, NumPy, Scikit-learn, Streamlit, Plotly, Joblib.

## Project structure
```text
Healthcare_Risk_Stratification_App/
├── app.py
├── data/
│   └── healthcare_patients.csv
├── models/
│   ├── metrics.json
│   └── risk_model.joblib
├── src/
│   ├── eda.py
│   └── train_model.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Run locally
1. Install Python 3.10 or later.
2. Open this folder in VS Code.
3. Create and activate a virtual environment (Windows PowerShell):
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
   If PowerShell blocks activation, use Command Prompt:
   ```bat
   venv\Scripts\activate.bat
   ```
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
5. Start the app:
   ```bash
   streamlit run app.py
   ```

## Re-train the model
From the project root:
```bash
python src/train_model.py
```

## Run exploratory analysis
```bash
python src/eda.py
```

## Model evaluation
The included `models/metrics.json` contains the metrics from the fixed train/test split. Scores are based on simulated data and should not be interpreted as evidence of clinical accuracy.

## Dataset fields
- `patient_id`: synthetic record identifier
- `pregnancies`, `glucose`, `blood_pressure`, `skin_thickness`, `insulin`, `bmi`, `diabetes_pedigree`, `age`: simulated input features
- `diabetes_outcome`: simulated binary target (0 or 1)

## Suggested resume description
**Healthcare Risk Stratification App | Python, Pandas, Scikit-learn, Streamlit**
- Built an end-to-end educational healthcare analytics application using a synthetic patient dataset.
- Cleaned and explored patient-style records, handled missing values with a Scikit-learn preprocessing pipeline, and trained a Random Forest classifier.
- Developed an interactive Streamlit dashboard to display dataset summaries, model evaluation metrics, and illustrative probability estimates.

Adjust the resume bullets to reflect the work you have personally reviewed and can explain in an interview.
