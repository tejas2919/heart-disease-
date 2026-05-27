import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.model_selection import cross_val_score
import joblib

def create_advanced_dashboard():
    """Create an advanced analytics dashboard"""
    
    # Load data
    try:
        data = pd.read_csv("heart.csv")
        model = joblib.load("heart_model.pkl")
        scaler = joblib.load("scaler.pkl")
    except:
        st.error("Required files not found. Please ensure heart.csv and model files are present.")
        return
    
    st.markdown("## 📊 Advanced Analytics Dashboard")
    
    # Data Overview
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Patients", len(data), f"+{len(data[data['target']==1])} with disease")
    
    with col2:
        st.metric("Disease Rate", f"{(data['target'].mean()*100):.1f}%", 
                 f"{len(data[data['target']==1])} patients")
    
    with col3:
        st.metric("Average Age", f"{data['age'].mean():.1f} years", 
                 f"Range: {data['age'].min()}-{data['age'].max()}")
    
    with col4:
        st.metric("Gender Distribution", f"{(data['sex'].mean()*100):.1f}% Male", 
                 f"{len(data[data['sex']==1])} males, {len(data[data['sex']==0])} females")
    
    # Advanced Visualizations
    tab1, tab2, tab3, tab4 = st.tabs(["📈 Data Distribution", "🎯 Risk Analysis", "🔬 Feature Correlations", "📊 Model Performance"])
    
    with tab1:
        create_data_distribution_charts(data)
    
    with tab2:
        create_risk_analysis_charts(data)
    
    with tab3:
        create_correlation_analysis(data)
    
    with tab4:
        create_model_performance_analysis(data, model, scaler)

def create_data_distribution_charts(data):
    """Create distribution charts for key features"""
    
    # Age distribution by target
    fig1 = px.histogram(data, x='age', color='target', 
                       title="Age Distribution by Heart Disease Status",
                       color_discrete_map={0: '#48dbfb', 1: '#ff6b6b'},
                       labels={'target': 'Heart Disease', 'age': 'Age'})
    fig1.update_layout(height=400)
    st.plotly_chart(fig1, use_container_width=True)
    
    # Gender and disease relationship
    gender_disease = data.groupby(['sex', 'target'], observed=False).size().unstack(fill_value=0)
    fig2 = px.bar(gender_disease, title="Heart Disease by Gender",
                  color_discrete_map={0: '#48dbfb', 1: '#ff6b6b'})
    fig2.update_layout(height=300)
    st.plotly_chart(fig2, use_container_width=True)
    
    # Blood pressure vs cholesterol
    fig3 = px.scatter(data, x='trestbps', y='chol', color='target',
                      title="Blood Pressure vs Cholesterol",
                      color_discrete_map={0: '#48dbfb', 1: '#ff6b6b'},
                      labels={'trestbps': 'Resting Blood Pressure', 'chol': 'Cholesterol'})
    fig3.update_layout(height=400)
    st.plotly_chart(fig3, use_container_width=True)

def create_risk_analysis_charts(data):
    """Create risk analysis visualizations"""
    
    # Risk factors analysis
    risk_factors = ['age', 'trestbps', 'chol', 'thalach']
    
    fig = make_subplots(rows=2, cols=2, subplot_titles=risk_factors)
    
    for i, factor in enumerate(risk_factors):
        row = (i // 2) + 1
        col = (i % 2) + 1
        
        # Box plot for each factor
        healthy = data[data['target'] == 0][factor]
        diseased = data[data['target'] == 1][factor]
        
        fig.add_trace(go.Box(y=healthy, name='Healthy', marker_color='#48dbfb'), row=row, col=col)
        fig.add_trace(go.Box(y=diseased, name='Diseased', marker_color='#ff6b6b'), row=row, col=col)
    
    fig.update_layout(height=600, title="Risk Factor Distribution by Disease Status")
    st.plotly_chart(fig, use_container_width=True)
    
    # Age groups analysis - Create a copy to avoid modifying original data
    data_copy = data.copy()
    data_copy['age_group'] = pd.cut(data_copy['age'], bins=[0, 40, 50, 60, 100], 
                                   labels=['<40', '40-50', '50-60', '60+'])
    age_disease = data_copy.groupby(['age_group', 'target'], observed=False).size().unstack(fill_value=0)
    
    fig_age = px.bar(age_disease, title="Heart Disease by Age Group",
                     color_discrete_map={0: '#48dbfb', 1: '#ff6b6b'})
    fig_age.update_layout(height=400)
    st.plotly_chart(fig_age, use_container_width=True)

def create_correlation_analysis(data):
    """Create correlation analysis visualizations"""
    
    # Correlation matrix
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    corr_matrix = data[numeric_cols].corr()
    
    fig = px.imshow(corr_matrix, 
                    title="Feature Correlation Matrix",
                    color_continuous_scale='RdBu_r',
                    aspect='auto')
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)
    
    # Top correlations with target
    target_corr = corr_matrix['target'].abs().sort_values(ascending=False)
    top_corr = target_corr[1:6]  # Exclude target itself
    
    fig_corr = px.bar(x=top_corr.values, y=top_corr.index,
                      title="Top Features Correlated with Heart Disease",
                      orientation='h')
    fig_corr.update_layout(height=400)
    st.plotly_chart(fig_corr, use_container_width=True)

def create_model_performance_analysis(data, model, scaler):
    """Create model performance visualizations"""
    
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import roc_curve, auc, confusion_matrix
    
    # Prepare data
    X = data.drop('target', axis=1)
    y = data['target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale features
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    fig_roc = go.Figure()
    fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, name=f'ROC Curve (AUC = {roc_auc:.3f})'))
    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name='Random', line=dict(dash='dash')))
    fig_roc.update_layout(title="ROC Curve", xaxis_title="False Positive Rate", 
                         yaxis_title="True Positive Rate", height=400)
    st.plotly_chart(fig_roc, use_container_width=True)
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    fig_cm = px.imshow(cm, text_auto=True, aspect='auto',
                       title="Confusion Matrix",
                       labels=dict(x="Predicted", y="Actual"),
                       color_continuous_scale='Blues')
    fig_cm.update_layout(height=400)
    st.plotly_chart(fig_cm, use_container_width=True)
    
    # Model metrics
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.3f}")
    
    with col2:
        st.metric("Precision", f"{precision_score(y_test, y_pred):.3f}")
    
    with col3:
        st.metric("Recall", f"{recall_score(y_test, y_pred):.3f}")
    
    with col4:
        st.metric("F1-Score", f"{f1_score(y_test, y_pred):.3f}")

def create_patient_comparison_tool():
    """Create a tool to compare multiple patients"""
    
    st.markdown("## 👥 Patient Comparison Tool")
    
    # Patient input forms
    num_patients = st.slider("Number of patients to compare", 2, 5, 2)
    
    patients_data = []
    
    for i in range(num_patients):
        st.markdown(f"### Patient {i+1}")
        
        col1, col2 = st.columns(2)
        
        with col1:
            age = st.number_input(f"Age (Patient {i+1})", min_value=18, max_value=100, value=54, key=f"age_{i}")
            sex = st.selectbox(f"Sex (Patient {i+1})", [("Male", 1), ("Female", 0)], key=f"sex_{i}")
            cp = st.selectbox(f"Chest Pain (Patient {i+1})", 
                            [("Typical Angina", 0), ("Atypical Angina", 1), ("Non-anginal", 2), ("Asymptomatic", 3)], key=f"cp_{i}")
            restbps = st.number_input(f"Blood Pressure (Patient {i+1})", min_value=80, max_value=200, value=130, key=f"bp_{i}")
            chol = st.number_input(f"Cholesterol (Patient {i+1})", min_value=100, max_value=600, value=246, key=f"chol_{i}")
        
        with col2:
            fbs = st.selectbox(f"Blood Sugar (Patient {i+1})", [("≤120 mg/dl", 0), (">120 mg/dl", 1)], key=f"fbs_{i}")
            restecg = st.selectbox(f"ECG (Patient {i+1})", 
                                 [("Normal", 0), ("ST-T Abnormality", 1), ("LVH", 2)], key=f"ecg_{i}")
            thalach = st.number_input(f"Max Heart Rate (Patient {i+1})", min_value=60, max_value=220, value=150, key=f"hr_{i}")
            exang = st.selectbox(f"Exercise Angina (Patient {i+1})", [("No", 0), ("Yes", 1)], key=f"exang_{i}")
            oldpeak = st.number_input(f"ST Depression (Patient {i+1})", min_value=0.0, max_value=10.0, value=1.0, step=0.1, key=f"st_{i}")
        
        # Additional parameters
        slope = st.selectbox(f"ST Slope (Patient {i+1})", 
                           [("Upsloping", 0), ("Flat", 1), ("Downsloping", 2)], key=f"slope_{i}")
        ca = st.selectbox(f"Major Vessels (Patient {i+1})", [0, 1, 2, 3], key=f"vessels_{i}")
        thal = st.selectbox(f"Thalassemia (Patient {i+1})", 
                          [("Normal", 0), ("Fixed Defect", 1), ("Reversible", 2)], key=f"thal_{i}")
        
        patients_data.append({
            "age": age,
            "sex": sex[1] if isinstance(sex, tuple) else sex,
            "cp": cp[1] if isinstance(cp, tuple) else cp,
            "trestbps": restbps,
            "chol": chol,
            "fbs": fbs[1] if isinstance(fbs, tuple) else fbs,
            "restecg": restecg[1] if isinstance(restecg, tuple) else restecg,
            "thalach": thalach,
            "exang": exang[1] if isinstance(exang, tuple) else exang,
            "oldpeak": oldpeak,
            "slope": slope[1] if isinstance(slope, tuple) else slope,
            "ca": ca,
            "thal": thal[1] if isinstance(thal, tuple) else thal,
        })
    
    if st.button("🔍 Compare Patients"):
        # Predict for all patients
        model, scaler, feature_names = load_artifacts()
        
        results = []
        for i, patient_data in enumerate(patients_data):
            input_df = pd.DataFrame([patient_data])
            input_df = input_df[feature_names]
            X_scaled = scaler.transform(input_df)
            prob = model.predict_proba(X_scaled)[0, 1]
            results.append(prob)
        
        # Create comparison chart
        fig = px.bar(x=[f"Patient {i+1}" for i in range(num_patients)], 
                    y=results,
                    title="Risk Comparison Across Patients",
                    color=results,
                    color_continuous_scale='RdYlBu_r')
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
        
        # Results table
        comparison_df = pd.DataFrame({
            'Patient': [f"Patient {i+1}" for i in range(num_patients)],
            'Risk Probability': [f"{prob:.1%}" for prob in results],
            'Risk Level': ['High' if prob > 0.7 else 'Medium' if prob > 0.4 else 'Low' for prob in results]
        })
        
        st.dataframe(comparison_df, use_container_width=True)

@st.cache_resource
def load_artifacts():
    model = joblib.load("heart_model.pkl")
    scaler = joblib.load("scaler.pkl")
    feature_names = joblib.load("feature_names.pkl")
    return model, scaler, feature_names
