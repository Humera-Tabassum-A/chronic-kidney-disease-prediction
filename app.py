import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, accuracy_score
import base64
import io

# Thematic layout - set page config
st.set_page_config(page_title="CKD Predictor", page_icon="🧬", layout="wide")

# Header with logo/icon
st.markdown("""
    <div style='text-align: center;'>
        <h1 style='color:#2E8BC0;'>Chronic Kidney Disease (CKD) Prediction</h1>
        <p style='color:#145DA0;'>AI-powered risk analysis using clinical data</p>
    </div>
    """, unsafe_allow_html=True)

# Welcome / Instructions
st.markdown("""
    ### Welcome to the CKD Prediction App
    Fill in the patient details below. The app will use Machine Learning to predict the presence of Chronic Kidney Disease and assess the risk level.
    You can select which models to use from the sidebar.
""")

# Load and preprocess data
df = pd.read_csv("Kidney_data.csv")
df = df.dropna(subset=['classification'])
df['classification'] = df['classification'].astype(str).str.strip().str.lower().replace({'ckd': 'CKD', 'notckd': 'Not CKD'})
df = df[df['classification'].isin(['CKD', 'Not CKD'])]
y = df['classification'].map({'Not CKD': 0, 'CKD': 1})

X = df.drop(columns=['classification'])
X = X.fillna(X.median(numeric_only=True))
X = X.fillna("Unknown")
X_encoded = pd.get_dummies(X, drop_first=True)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_encoded)

# Model training
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
xgb_model = XGBClassifier(eval_metric='logloss', random_state=42)
svm_model = SVC(probability=True, random_state=42)
rf_model.fit(X_train, y_train)
xgb_model.fit(X_train, y_train)
svm_model.fit(X_train, y_train)
ensemble_model = VotingClassifier(
    estimators=[('Random Forest', rf_model), ('XGBoost', xgb_model), ('SVM', svm_model)],
    voting='soft')
ensemble_model.fit(X_train, y_train)

# Sidebar
st.sidebar.title("Model Selection")
model_options = ["SVM", "Random Forest", "XGBoost", "Ensemble"]
selected_models = st.sidebar.multiselect("Select model(s) to use", options=model_options + ["ALL"], default="ALL")
if "ALL" in selected_models:
    selected_models = model_options

st.write("### Enter Patient Details:")

# Input form
user_input = {}
with st.expander("🧍 Demographic & Basic Info"):
    cols = st.columns(2)
    for i, col in enumerate(X.columns[:len(X.columns)//2]):
        if X[col].dtype == 'object':
            user_input[col] = cols[i % 2].selectbox(col, options=df[col].unique())
        else:
            user_input[col] = cols[i % 2].number_input(col, min_value=0.0, format="%.2f")

with st.expander("🧪 Lab Results & Vitals"):
    cols = st.columns(2)
    for i, col in enumerate(X.columns[len(X.columns)//2:]):
        if X[col].dtype == 'object':
            user_input[col] = cols[i % 2].selectbox(col, options=df[col].unique())
        else:
            user_input[col] = cols[i % 2].number_input(col, min_value=0.0, format="%.2f")

# Prediction
if st.button("🔍 Predict"):
    with st.spinner("Predicting..."):
        input_df = pd.DataFrame([user_input])
        input_df = pd.get_dummies(input_df)
        input_df = input_df.reindex(columns=X_encoded.columns, fill_value=0)
        input_scaled = scaler.transform(input_df)

        def assign_risk(prob):
            if prob < 0.3:
                return "<span style='color:green'><b>Low Risk</b></span>"
            elif prob < 0.7:
                return "<span style='color:orange'><b>Medium Risk</b></span>"
            else:
                return "<span style='color:red'><b>High Risk</b></span>"

        results = []

        for model_name in selected_models:
            model = {
                "SVM": svm_model,
                "Random Forest": rf_model,
                "XGBoost": xgb_model,
                "Ensemble": ensemble_model
            }[model_name]

            prediction = model.predict(input_scaled)[0]
            proba = model.predict_proba(input_scaled)[0][1]
            risk = assign_risk(proba)

            st.markdown(f"### Results using {model_name}:")
            st.write(f"**Prediction**: {'CKD' if prediction == 1 else 'Not CKD'}")
            st.markdown(f"**Probability of CKD**: {proba:.2f}")
            st.markdown(f"**Risk Level**: {risk}", unsafe_allow_html=True)

            # Save results for comparison and export
            y_pred_test = model.predict(X_test)
            acc = accuracy_score(y_test, y_pred_test)
            auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
            results.append({"Model": model_name, "Prediction": 'CKD' if prediction == 1 else 'Not CKD', "Probability": proba, "Accuracy": acc, "ROC AUC": auc})

        if results:
            st.write("### 📊 Model Comparison:")
            df_results = pd.DataFrame(results).set_index("Model")
            st.dataframe(df_results)

            # Downloadable CSV
            csv = df_results.to_csv().encode('utf-8')
            b64 = base64.b64encode(csv).decode()
            href = f'<a href="data:file/csv;base64,{b64}" download="prediction_report.csv">📥 Download Report as CSV</a>'
            st.markdown(href, unsafe_allow_html=True)

# Light/dark mode-aware styling (Streamlit handles this automatically with theme configs)
