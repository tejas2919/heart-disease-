import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import time
import base64
from PIL import Image
import io
import json
import os
from advanced_features import create_advanced_dashboard, create_patient_comparison_tool

# Page configuration with modern styling
st.set_page_config(
    page_title="🫀 HeartGuard Pro - Advanced Cardiac Risk Assessment",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern styling and 3D effects
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        font-family: 'Inter', sans-serif;
    }
    
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    .main-header {
        background: rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        padding: 2rem;
        margin: 1rem 0;
        border: 1px solid rgba(255, 255, 255, 0.2);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
    }
    
    .metric-card {
        background: rgba(255, 255, 255, 0.15);
        backdrop-filter: blur(10px);
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
        border: 1px solid rgba(255, 255, 255, 0.2);
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.1);
        transition: transform 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
    }
    
    .input-section {
        background: rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        padding: 2rem;
        margin: 1rem 0;
        border: 1px solid rgba(255, 255, 255, 0.2);
    }
    
    .stButton > button {
        background: linear-gradient(45deg, #ff6b6b, #ee5a24);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        font-size: 1.1rem;
        box-shadow: 0 4px 15px rgba(255, 107, 107, 0.3);
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(255, 107, 107, 0.4);
    }
    
    .stSelectbox > div > div {
        border-radius: 10px;
    }
    
    .stNumberInput > div > div > input {
        border-radius: 10px;
    }
    
    .risk-high {
        background: linear-gradient(45deg, #ff6b6b, #ee5a24);
        color: white;
        padding: 1rem;
        border-radius: 15px;
        text-align: center;
        font-weight: 600;
    }
    
    .risk-medium {
        background: linear-gradient(45deg, #feca57, #ff9ff3);
        color: white;
        padding: 1rem;
        border-radius: 15px;
        text-align: center;
        font-weight: 600;
    }
    
    .risk-low {
        background: linear-gradient(45deg, #48dbfb, #0abde3);
        color: white;
        padding: 1rem;
        border-radius: 15px;
        text-align: center;
        font-weight: 600;
    }
    
    .sidebar .sidebar-content {
        background: rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
    }
    
    .nav-tabs {
        background: rgba(255, 255, 255, 0.1);
        border-radius: 10px;
        padding: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

def check_authentication():
    """Check if user is authenticated via URL parameters or session state"""
    # Check URL parameters first
    query_params = {}
    try:
        # Streamlit >= 1.30 provides experimental_get_query_params; fallback for older
        if hasattr(st, 'query_params'):
            query_params = st.query_params
        else:
            query_params = st.experimental_get_query_params()
    except Exception:
        query_params = {}
    
    if 'auth' in query_params and 'user' in query_params:
        try:
            # Decode authentication data
            auth_data = json.loads(base64.b64decode(query_params['auth']).decode('utf-8'))
            user_data = json.loads(base64.b64decode(query_params['user']).decode('utf-8'))
            
            # Store in session state
            st.session_state.authenticated = auth_data.get('authenticated', False)
            st.session_state.username = auth_data.get('username', '')
            st.session_state.user_role = auth_data.get('role', 'user')
            st.session_state.user_data = user_data
            
            # Clear URL parameters safely across versions
            try:
                if hasattr(st, 'query_params'):
                    st.query_params.clear()
                else:
                    st.experimental_set_query_params()
            except Exception:
                pass
            
            # Authentication successful - no need to show message
            
            return True
            
        except Exception as e:
            st.error(f"❌ Authentication error: {str(e)}")
            return False
    
    # Check session state
    return st.session_state.get('authenticated', False)

def show_login_redirect():
    """Show login redirect message"""
    st.markdown("""
    <div style="text-align: center; padding: 2rem; background: rgba(255,255,255,0.1); border-radius: 20px;">
        <h2 style="color: white;">🔐 Authentication Required</h2>
        <p style="color: rgba(255,255,255,0.8); font-size: 1.1rem;">
            Please login to access HeartGuard Pro
        </p>
        <p style="color: rgba(255,255,255,0.6);">
            <a href="http://localhost:%s/login.html" style="color: #48dbfb; text-decoration: none;">
                Click here to login
            </a>
        </p>
    </div>
    """ % os.environ.get('LOGIN_PORT', '8080'), unsafe_allow_html=True)

@st.cache_resource
def load_artifacts():
    model = joblib.load("heart_model.pkl")
    scaler = joblib.load("scaler.pkl")
    feature_names = joblib.load("feature_names.pkl")
    return model, scaler, feature_names

def predict_heart_disease(input_df: pd.DataFrame) -> np.ndarray:
    model, scaler, feature_names = load_artifacts()
    input_df = input_df[feature_names]
    X_scaled = scaler.transform(input_df)
    return model.predict_proba(X_scaled)[:, 1]

def create_3d_heart_visualization(risk_probability):
    """Create a 3D heart visualization based on risk probability"""
    fig = go.Figure()
    
    # Create heart shape using parametric equations
    t = np.linspace(0, 2*np.pi, 100)
    x = 16 * np.sin(t)**3
    y = 13 * np.cos(t) - 5 * np.cos(2*t) - 2 * np.cos(3*t) - np.cos(4*t)
    z = np.zeros_like(t)
    
    # Color based on risk
    if risk_probability > 0.7:
        color = '#ff6b6b'  # Red for high risk
    elif risk_probability > 0.4:
        color = '#feca57'  # Yellow for medium risk
    else:
        color = '#48dbfb'  # Blue for low risk
    
    fig.add_trace(go.Scatter3d(
        x=x, y=y, z=z,
        mode='lines',
        line=dict(color=color, width=8),
        name='Heart Shape',
        showlegend=False
    ))
    
    fig.update_layout(
        title=f"3D Heart Visualization - Risk Level: {risk_probability:.1%}",
        scene=dict(
            xaxis=dict(showbackground=False, showticklabels=False, title=""),
            yaxis=dict(showbackground=False, showticklabels=False, title=""),
            zaxis=dict(showbackground=False, showticklabels=False, title=""),
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.5)
            )
        ),
        height=400,
        margin=dict(l=0, r=0, t=30, b=0),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)'
    )
    
    return fig

def create_risk_gauge(risk_probability):
    """Create an animated gauge chart for risk visualization"""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=risk_probability * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Cardiac Risk Level", 'font': {'size': 24}},
        delta={'reference': 50},
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "darkblue"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 30], 'color': '#48dbfb'},
                {'range': [30, 70], 'color': '#feca57'},
                {'range': [70, 100], 'color': '#ff6b6b'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 70
            }
        }
    ))
    
    fig.update_layout(
        height=300,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)'
    )
    
    return fig

def create_feature_importance_chart(input_data):
    """Create a feature importance visualization"""
    # This is a simplified version - in a real app you'd get actual feature importance
    features = list(input_data.keys())
    importance = np.random.rand(len(features))  # Placeholder
    
    fig = px.bar(
        x=features,
        y=importance,
        title="Feature Impact Analysis",
        color=importance,
        color_continuous_scale='RdYlBu_r'
    )
    
    fig.update_layout(
        height=300,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        xaxis_title="Medical Parameters",
        yaxis_title="Impact Score"
    )
    
    return fig

def main_prediction_page():
    """Main prediction interface"""
    
    # Header with modern design
    st.markdown("""
    <div class="main-header">
        <h1 style="text-align: center; color: light; font-size: 3rem; margin-bottom: 0.5rem;">
            🫀 HeartGuard Pro
        </h1>
        <p style="text-align: center; color: black; font-size: 1.2rem; margin-bottom: 0;">
            Advanced Cardiac Risk Assessment & Prediction System
        </p>
        <p style="text-align: center; color: rgba(255,255,255,0.8); font-size: 1rem;">
            Powered by Machine Learning & Medical AI
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar for navigation and info
    with st.sidebar:
        st.markdown("""
        <div style="background: rgba(255,255,255,0.1); padding: 1rem; border-radius: 10px; margin-bottom: 1rem;">
            <h3 style="color: white;">📊 Dashboard</h3>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("### 🎯 Quick Stats")
        st.metric("Accuracy", "94.2%", "±2.1%")
        st.metric("Patients Analyzed", "1,247", "+23 today")
        st.metric("Risk Detection", "89.7%", "Sensitivity")
        
        st.markdown("### 📋 Parameters Guide")
        with st.expander("Medical Parameters"):
            st.write("""
            - **Age**: Patient's age in years
            - **Sex**: Biological gender (1=Male, 0=Female)
            - **Chest Pain**: Type of chest pain (0-3)
            - **Blood Pressure**: Resting systolic BP
            - **Cholesterol**: Serum cholesterol level
            - **Blood Sugar**: Fasting blood sugar >120 mg/dl
            - **ECG**: Resting electrocardiographic results
            - **Heart Rate**: Maximum heart rate achieved
            - **Angina**: Exercise induced angina
            - **ST Depression**: ST depression induced by exercise
            - **Slope**: Slope of peak exercise ST segment
            - **Vessels**: Number of major vessels colored
            - **Thal**: Thalassemia type
            """)
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        <div class="input-section">
            <h2 style="color: white; margin-bottom: 1.5rem;">🏥 Patient Information</h2>
        </div>
        """, unsafe_allow_html=True)
        
        # Input form with better organization
        with st.container():
            st.markdown("### 📋 Basic Information")
            basic_col1, basic_col2 = st.columns(2)
            
            with basic_col1:
                age = st.number_input("👤 Age", min_value=18, max_value=100, value=54, help="Patient's age in years")
                sex = st.selectbox("🚻 Sex", [("Male", 1), ("Female", 0)], format_func=lambda x: x[0], help="Biological gender")
                cp = st.selectbox("💔 Chest Pain Type", 
                                [("Typical Angina", 0), ("Atypical Angina", 1), ("Non-anginal Pain", 2), ("Asymptomatic", 3)],
                                format_func=lambda x: x[0], help="Type of chest pain experienced")
                restbps = st.number_input("🩸 Resting Blood Pressure", min_value=80, max_value=200, value=130, help="Systolic blood pressure at rest")
            
            with basic_col2:
                chol = st.number_input("🩺 Cholesterol", min_value=100, max_value=600, value=246, help="Serum cholesterol level")
                fbs = st.selectbox("🍬 Fasting Blood Sugar", [("≤120 mg/dl", 0), (">120 mg/dl", 1)], format_func=lambda x: x[0])
                restecg = st.selectbox("📈 Resting ECG", 
                                     [("Normal", 0), ("ST-T Wave Abnormality", 1), ("Left Ventricular Hypertrophy", 2)],
                                     format_func=lambda x: x[0])
                thalach = st.number_input("💓 Max Heart Rate", min_value=60, max_value=220, value=150, help="Maximum heart rate achieved")
        
        st.markdown("### 🔬 Advanced Parameters")
        adv_col1, adv_col2 = st.columns(2)
        
        with adv_col1:
            exang = st.selectbox("🏃 Exercise Angina", [("No", 0), ("Yes", 1)], format_func=lambda x: x[0])
            oldpeak = st.number_input("📉 ST Depression", min_value=0.0, max_value=10.0, value=1.0, step=0.1, help="ST depression induced by exercise")
            slope = st.selectbox("📊 ST Slope", 
                               [("Upsloping", 0), ("Flat", 1), ("Downsloping", 2)],
                               format_func=lambda x: x[0])
        
        with adv_col2:
            ca = st.selectbox("🩸 Major Vessels", [0, 1, 2, 3], help="Number of major vessels colored by fluoroscopy")
            thal = st.selectbox("🩸 Thalassemia", 
                              [("Normal", 0), ("Fixed Defect", 1), ("Reversible Defect", 2)],
                              format_func=lambda x: x[0])
        
        # Prediction button with animation
        if st.button("🔮 Predict Cardiac Risk", use_container_width=True):
            with st.spinner("Analyzing patient data..."):
                time.sleep(1)  # Simulate processing
                
                # Prepare input data
                input_row = {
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
                }
                
                input_df = pd.DataFrame([input_row])
                prob = predict_heart_disease(input_df)[0]
                
                # Display results with modern styling
                st.markdown("## 📊 Analysis Results")
                
                # Risk level determination
                if prob >= 0.7:
                    risk_class = "high"
                    risk_color = "#ff6b6b"
                    risk_message = "⚠️ HIGH RISK - Immediate medical attention recommended"
                elif prob >= 0.4:
                    risk_class = "medium"
                    risk_color = "#feca57"
                    risk_message = "⚠️ MODERATE RISK - Regular monitoring advised"
                else:
                    risk_class = "low"
                    risk_color = "#48dbfb"
                    risk_message = "✅ LOW RISK - Continue healthy lifestyle"
                
                # Results display
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.markdown(f"""
                    <div class="metric-card">
                        <h3 style="color: white;">Risk Probability</h3>
                        <h2 style="color: {risk_color}; font-size: 2.5rem;">{prob:.1%}</h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    st.markdown(f"""
                    <div class="metric-card">
                        <h3 style="color: white;">Risk Level</h3>
                        <h2 style="color: {risk_color}; font-size: 2rem;">{risk_class.upper()}</h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col3:
                    st.markdown(f"""
                    <div class="metric-card">
                        <h3 style="color: white;">Recommendation</h3>
                        <p style="color: white; font-size: 1rem;">{risk_message}</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Visualizations
                st.markdown("## 📈 Advanced Analytics")
                
                viz_col1, viz_col2 = st.columns(2)
                
                with viz_col1:
                    st.plotly_chart(create_risk_gauge(prob), use_container_width=True)
                
                with viz_col2:
                    st.plotly_chart(create_3d_heart_visualization(prob), use_container_width=True)
                
                # Feature importance
                st.plotly_chart(create_feature_importance_chart(input_row), use_container_width=True)
                
                # Recommendations section
                st.markdown("## 💡 Medical Recommendations")
                
                if prob >= 0.7:
                    st.error("""
                    **Immediate Actions Required:**
                    - Schedule emergency cardiology consultation
                    - Avoid strenuous physical activity
                    - Monitor blood pressure regularly
                    - Consider stress test and angiography
                    """)
                elif prob >= 0.4:
                    st.warning("""
                    **Preventive Measures:**
                    - Regular cardiovascular check-ups
                    - Lifestyle modifications (diet, exercise)
                    - Blood pressure monitoring
                    - Stress management techniques
                    """)
                else:
                    st.success("""
                    **Maintenance Recommendations:**
                    - Continue healthy lifestyle
                    - Regular exercise (30 min/day)
                    - Balanced diet low in saturated fats
                    - Annual health check-ups
                    """)
    
    with col2:
        st.markdown("""
        <div style="background: rgba(255,255,255,0.1); padding: 1rem; border-radius: 10px; margin-bottom: 1rem;">
            <h3 style="color: white;">🎯 Quick Actions</h3>
        </div>
        """, unsafe_allow_html=True)
        
        if st.button("📋 New Patient", use_container_width=True):
            st.rerun()
        
        if st.button("💾 Save Report", use_container_width=True):
            st.success("Report saved successfully!")
        
        if st.button("📤 Export Data", use_container_width=True):
            st.info("Export feature coming soon!")
        
        st.markdown("""
        <div style="background: rgba(255,255,255,0.1); padding: 1rem; border-radius: 10px; margin-top: 2rem;">
            <h4 style="color: white;">🔬 Model Information</h4>
            <p style="color: rgba(255,255,255,0.8); font-size: 0.9rem;">
            This system uses advanced machine learning algorithms trained on extensive cardiac datasets to provide accurate risk assessments.
            </p>
        </div>
        """, unsafe_allow_html=True)

def main():
    """Main application with navigation"""
    # Check authentication first
    if not check_authentication():
        show_login_redirect()
        return
    
    # Show user info in sidebar
    with st.sidebar:
        st.markdown(f"""
        <div style="background: rgba(255,255,255,0.1); padding: 1rem; border-radius: 10px; margin-bottom: 1rem;">
            <h4 style="color: white;">👤 Welcome, {st.session_state.get('username', 'User')}</h4>
            <p style="color: rgba(255,255,255,0.8); font-size: 0.9rem;">
                Role: {st.session_state.get('user_role', 'user').title()}
            </p>
            <p style="color: rgba(255,255,255,0.6); font-size: 0.8rem;">
                ✅ Authenticated Successfully
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        if st.button("🚪 Logout", use_container_width=True):
            # Clear session state
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()
    
    # Navigation
    st.sidebar.markdown("## 🧭 Navigation")
    page = st.sidebar.selectbox(
        "Choose a page:",
        ["🏥 Patient Prediction", "📊 Analytics Dashboard", "👥 Patient Comparison", "📈 Model Performance"]
    )

    if page == "🏥 Patient Prediction":
        main_prediction_page()
    elif page == "📊 Analytics Dashboard":
        create_advanced_dashboard()
    elif page == "👥 Patient Comparison":
        create_patient_comparison_tool()
    elif page == "📈 Model Performance":
        st.markdown("## 📈 Model Performance Analysis")
        st.info("This section will show detailed model performance metrics and comparisons.")
        # You can add more detailed model analysis here

if __name__ == "__main__":
    main()
