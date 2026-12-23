
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.markdown("""
<div class="hero">

    <h1>❤️ Heart Disease Prediction AI</h1>

    <p>Machine Learning Based Clinical Decision Support System</p>

    <p>Predict Heart Disease Risk with Artificial Intelligence</p>

</div>
""", unsafe_allow_html=True)


# =====================================================
# 2. MODEL PATH
# =====================================================

MODEL_PATH = Path(__file__).parent / "heart_model.pkl"


# =====================================================
# 3. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #0f172a, #172554, #0f172a);
}

h1, h2, h3, h4, p, label {
    color: white !important;
}

[data-testid="stSidebar"] {
    background: #111827;
}

[data-testid="stMetric"] {
    background: #1e293b;
    padding: 18px;
    border-radius: 15px;
    border: 1px solid #334155;
}

.stButton > button {
    width: 100%;
    height: 55px;
    border-radius: 12px;
    border: none;
    color: white;
    font-size: 19px;
    font-weight: bold;
    background: linear-gradient(90deg, #2563eb, #06b6d4);
    transition: 0.3s;
}

.stButton > button:hover {
    transform: scale(1.03);
    box-shadow: 0 0 20px #06b6d4;
}

/* HERO SECTION */

.hero {
    padding: 35px;
    text-align: center;
    border-radius: 20px;
    background: linear-gradient(120deg, #1d4ed8, #0891b2, #7c3aed);
    background-size: 200% 200%;
    animation: gradientMove 6s ease infinite;
    box-shadow: 0 0 25px rgba(6, 182, 212, 0.3);
}

.hero h1 {
    color: white !important;
    font-size: 40px;
}

.hero p {
    color: #e0f2fe !important;
    font-size: 18px;
}

/* ANIMATIONS */

@keyframes gradientMove {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

@keyframes floatCard {
    0% { transform: translateY(0px); }
    50% { transform: translateY(-10px); }
    100% { transform: translateY(0px); }
}

@keyframes glow {
    0% { box-shadow: 0 0 20px rgba(56,189,248,.25); }
    50% { box-shadow: 0 0 45px rgba(56,189,248,.75); }
    100% { box-shadow: 0 0 20px rgba(56,189,248,.25); }
}

@keyframes textGlow {
    0% { text-shadow: 0 0 10px #38BDF8, 0 0 20px #2563EB; }
    50% { text-shadow: 0 0 20px white, 0 0 45px #38BDF8; }
    100% { text-shadow: 0 0 10px #38BDF8, 0 0 20px #2563EB; }
}

/* FOOTER CARD */

.credit-card {
    margin-top: 80px;
    padding: 60px;
    border-radius: 35px;
    background: rgba(255,255,255,.08);
    backdrop-filter: blur(25px);
    border: 1px solid rgba(255,255,255,.18);
    animation: floatCard 6s ease-in-out infinite,
               glow 4s infinite;
    text-align: center;
    overflow: hidden;
    position: relative;
}

.credit-card::before {
    content: "";
    position: absolute;
    width: 350px;
    height: 350px;
    background: #38BDF8;
    opacity: .18;
    filter: blur(90px);
    top: -180px;
    right: -120px;
    border-radius: 50%;
    pointer-events: none;
}

.credit-card::after {
    content: "";
    position: absolute;
    width: 280px;
    height: 280px;
    background: #2563EB;
    opacity: .15;
    filter: blur(80px);
    bottom: -140px;
    left: -120px;
    border-radius: 50%;
    pointer-events: none;
}

.developer-icon {
    font-size: 70px;
    position: relative;
    z-index: 1;
}

.developer-label {
    font-size: 22px;
    color: #94A3B8 !important;
    letter-spacing: 3px;
    position: relative;
    z-index: 1;
}

.name {
    font-size: 62px;
    font-weight: 900;
    letter-spacing: 5px;
    color: white !important;
    animation: textGlow 3s infinite;
    margin-bottom: 10px;
    position: relative;
    z-index: 1;
}

.role {
    font-size: 28px;
    font-weight: 600;
    color: #E2E8F0 !important;
    position: relative;
    z-index: 1;
}

.tag {
    margin-top: 25px;
    font-size: 22px;
    color: white !important;
    letter-spacing: 2px;
    position: relative;
    z-index: 1;
}

.line {
    width: 220px;
    height: 4px;
    margin: 20px auto 25px;
    background: linear-gradient(90deg,#38BDF8,#2563EB,#06B6D4);
    border-radius: 20px;
    position: relative;
    z-index: 1;
}

.footerText {
    font-size: 18px;
    color: #CBD5E1 !important;
    margin-top: 25px;
    position: relative;
    z-index: 1;
}

hr {
    border-color: #334155;
}

@media (max-width: 768px) {
    .credit-card {
        padding: 30px 15px;
    }

    .name {
        font-size: 34px;
        letter-spacing: 2px;
    }

    .role {
        font-size: 21px;
    }

    .tag {
        font-size: 15px;
        letter-spacing: 0;
    }

    .footerText {
        font-size: 15px;
    }
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 4. LOAD MACHINE LEARNING MODEL
# =====================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


try:

    model = load_model()

    MODEL_NAME = type(model).__name__

    MODEL_FEATURES = getattr(
        model,
        "feature_names_in_",
        None
    )

except Exception as e:

    st.error("Unable to load the machine learning model.")
    st.exception(e)
    st.stop()


# =====================================================
# 5. SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown(
        "<h1 style='text-align:center;'>❤️ Heart AI</h1>",
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.subheader("About Project")

    st.write(
        "An AI-powered system that predicts heart disease "
        "risk using Machine Learning."
    )

    st.markdown("---")

    st.success(f"Model: {MODEL_NAME}")

    st.info("Dataset: Heart Disease Dataset")

    st.markdown("---")

    st.subheader("Main Features")

    st.write("""
    - Age
    - Blood Pressure
    - Cholesterol
    - Heart Rate
    - Chest Pain
    - ECG
    - Thalassemia
    """)

    st.markdown("---")

    st.caption("Developed with Python & Streamlit")


# =====================================================
# 6. HEADER
# =====================================================

st.markdown("""
<div class="hero">

    <h1>❤️ Heart Disease Prediction AI</h1>

    <p>Machine Learning Based Clinical Decision Support System</p>

    <p>Predict Heart Disease Risk with Artificial Intelligence</p>

</div>
""", unsafe_allow_html=True)

st.write("")


# =====================================================
# 7. PROJECT OVERVIEW
# =====================================================

m1, m2, m3, m4 = st.columns(4)

m1.metric("Dataset", "1025 Records")
m2.metric("Features", "21")
m3.metric("Algorithm", MODEL_NAME)
m4.metric("Model Status", "Loaded Successfully")

st.markdown("---")


# =====================================================
# 8. APPLICATION TABS
# =====================================================

tab1, tab2, tab3 = st.tabs([
    "🔍 Prediction",
    "📊 Model Information",
    "ℹ️ About Project"
])


# =====================================================
# TAB 1: PREDICTION
# =====================================================

with tab1:

    st.header("👨‍⚕️ Patient Information")

    st.write(
        "Enter the patient's medical information below."
    )

    col1, col2 = st.columns(2)

    with col1:

        age = st.number_input(
            "Age",
            min_value=20,
            max_value=100,
            value=50
        )

        sex = st.selectbox(
            "Sex",
            ["Female", "Male"]
        )

        trestbps = st.number_input(
            "Resting Blood Pressure",
            min_value=80,
            max_value=250,
            value=120
        )

        chol = st.number_input(
            "Cholesterol",
            min_value=100,
            max_value=600,
            value=200
        )

        fbs = st.selectbox(
            "Fasting Blood Sugar > 120",
            [0, 1]
        )

        thalach = st.number_input(
            "Maximum Heart Rate",
            min_value=60,
            max_value=220,
            value=150
        )

    with col2:

        exang = st.selectbox(
            "Exercise Induced Angina",
            [0, 1]
        )

        oldpeak = st.number_input(
            "Old Peak",
            min_value=0.0,
            max_value=10.0,
            value=1.0
        )

        ca = st.selectbox(
            "Number of Major Vessels",
            [0, 1, 2, 3]
        )

        cp = st.selectbox(
            "Chest Pain Type",
            [0, 1, 2, 3]
        )

        restecg = st.selectbox(
            "Rest ECG",
            [0, 1, 2]
        )

        slope = st.selectbox(
            "Slope",
            [0, 1, 2]
        )

        thal = st.selectbox(
            "Thal",
            [0, 1, 2, 3]
        )

    st.markdown("---")


    # =================================================
    # 9. PREDICTION
    # =================================================

    if st.button("🔍 Analyze Patient & Predict"):

        # One-Hot Encoding

        cp_1 = 1 if cp == 1 else 0
        cp_2 = 1 if cp == 2 else 0
        cp_3 = 1 if cp == 3 else 0

        restecg_1 = 1 if restecg == 1 else 0
        restecg_2 = 1 if restecg == 2 else 0

        slope_1 = 1 if slope == 1 else 0
        slope_2 = 1 if slope == 2 else 0

        thal_1 = 1 if thal == 1 else 0
        thal_2 = 1 if thal == 2 else 0
        thal_3 = 1 if thal == 3 else 0


        # Feature Engineering

        chol_bp_ratio = chol / trestbps

        heart_rate_age_ratio = thalach / age


        # Prepare Input Data

        input_data = pd.DataFrame([{

            "age": age,
            "sex": 1 if sex == "Male" else 0,
            "trestbps": trestbps,
            "chol": chol,
            "fbs": fbs,
            "thalach": thalach,
            "exang": exang,
            "oldpeak": oldpeak,
            "ca": ca,

            "cp_1": cp_1,
            "cp_2": cp_2,
            "cp_3": cp_3,

            "restecg_1": restecg_1,
            "restecg_2": restecg_2,

            "slope_1": slope_1,
            "slope_2": slope_2,

            "thal_1": thal_1,
            "thal_2": thal_2,
            "thal_3": thal_3,

            "chol_bp_ratio": chol_bp_ratio,
            "heart_rate_age_ratio": heart_rate_age_ratio

        }])


        # Match Training Feature Order

        try:

            if MODEL_FEATURES is not None:

                expected_features = list(MODEL_FEATURES)

                missing_features = [
                    feature for feature in expected_features
                    if feature not in input_data.columns
                ]

                if missing_features:
                    raise ValueError(
                        f"Missing features: {missing_features}"
                    )

                input_data = input_data[expected_features]

            elif hasattr(model, "n_features_in_"):

                if input_data.shape[1] != model.n_features_in_:
                    raise ValueError(
                        f"Expected {model.n_features_in_} features, "
                        f"but received {input_data.shape[1]}."
                    )


            # Model Prediction

            with st.spinner("Analyzing Patient Data..."):

                prediction = model.predict(input_data)

                if not hasattr(model, "predict_proba"):
                    raise AttributeError(
                        "This model does not support predict_proba()."
                    )

                probability = model.predict_proba(input_data)

                classes = list(model.classes_)

                if 1 not in classes or 0 not in classes:
                    raise ValueError(
                        "Expected model classes 0 and 1."
                    )

                heart_index = classes.index(1)
                healthy_index = classes.index(0)

                heart_probability = (
                    probability[0][heart_index] * 100
                )

                healthy_probability = (
                    probability[0][healthy_index] * 100
                )

        except Exception as e:

            st.error("Prediction failed.")
            st.exception(e)
            st.stop()


        # =================================================
        # 10. PREDICTION RESULTS
        # =================================================

        st.markdown("---")

        st.header("📊 Prediction Results")

        st.subheader("Prediction Probability")

        c1, c2 = st.columns(2)

        with c1:

            st.metric(
                "Healthy",
                f"{healthy_probability:.2f}%"
            )

        with c2:

            st.metric(
                "Heart Disease",
                f"{heart_probability:.2f}%"
            )


        # Prediction Result

        if prediction[0] == 1:

            st.error(
                "⚠️ The model predicts a positive result "
                "for heart disease."
            )

        else:

            st.success(
                "✅ The model predicts a negative result "
                "for heart disease."
            )


        # Gauge Chart

        st.subheader("❤️ Heart Disease Prediction Gauge")

        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=heart_probability,
                number={"suffix": "%"},
                title={
                    "text": "Model Predicted Probability"
                },
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#06b6d4"},
                    "steps": [
                        {
                            "range": [0, 30],
                            "color": "#14532d"
                        },
                        {
                            "range": [30, 70],
                            "color": "#854d0e"
                        },
                        {
                            "range": [70, 100],
                            "color": "#7f1d1d"
                        }
                    ]
                }
            )
        )

        gauge.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="white",
            height=350
        )

        st.plotly_chart(
            gauge,
            use_container_width=True,
            key="heart_gauge"
        )


        # Pie Chart

        st.subheader("Probability Distribution")

        pie = px.pie(
            names=["Healthy", "Heart Disease"],
            values=[
                healthy_probability,
                heart_probability
            ],
            hole=0.55,
            title="Prediction Probability"
        )

        pie.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="white"
        )

        st.plotly_chart(
            pie,
            use_container_width=True,
            key="heart_pie"
        )


        # Radar Chart

        st.subheader("Patient Health Indicators")

        radar_categories = [
            "Age",
            "Blood Pressure",
            "Cholesterol",
            "Heart Rate",
            "Old Peak"
        ]

        radar_values = [
            age,
            trestbps / 250 * 100,
            chol / 600 * 100,
            thalach / 220 * 100,
            oldpeak / 10 * 100
        ]

        radar = go.Figure()

        radar.add_trace(
            go.Scatterpolar(
                r=radar_values,
                theta=radar_categories,
                fill="toself",
                name="Patient Indicators"
            )
        )

        radar.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 100]
                )
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="white"
        )

        st.plotly_chart(
            radar,
            use_container_width=True,
            key="heart_radar"
        )


        # Bar Chart

        st.subheader("Patient Data Overview")

        bar_data = pd.DataFrame({
            "Feature": radar_categories,
            "Normalized Value (%)": radar_values
        })

        bar = px.bar(
            bar_data,
            x="Feature",
            y="Normalized Value (%)",
            color="Feature",
            title="Normalized Patient Indicators"
        )

        bar.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="white",
            showlegend=False
        )

        st.plotly_chart(
            bar,
            use_container_width=True,
            key="heart_bar"
        )


        # =================================================
        # 11. PATIENT SUMMARY
        # =================================================

        st.subheader("👤 Patient Summary")

        s1, s2, s3, s4 = st.columns(4)

        s1.metric("Age", age)
        s2.metric("Heart Rate", thalach)
        s3.metric("Blood Pressure", trestbps)
        s4.metric("Cholesterol", chol)


        # =================================================
        # 12. HEALTH RECOMMENDATIONS
        # =================================================

        st.markdown("---")

        st.subheader("❤️ Health Recommendations")

        st.write("""
        - 🚶 Regular physical activity.
        - 🥗 Maintain a balanced diet.
        - 🚭 Avoid smoking.
        - 🧂 Limit excessive salt intake.
        - 💤 Maintain healthy sleep habits.
        - 🩺 Follow up with a healthcare professional.
        """)

        st.warning(
            "This application is an educational prediction tool, "
            "not a medical diagnosis. Always consult a qualified "
            "healthcare professional."
        )


# =====================================================
# TAB 2: MODEL INFORMATION
# =====================================================

with tab2:

    st.header("📊 Model Information")

    st.success(
        f"Currently Loaded Model: {MODEL_NAME}"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Algorithm",
        MODEL_NAME
    )

    c2.metric(
        "Input Features",
        getattr(model, "n_features_in_", "N/A")
    )

    c3.metric(
        "Classes",
        len(model.classes_)
    )

    st.markdown("---")

    st.subheader("Model Parameters")

    if hasattr(model, "get_params"):

        parameters = model.get_params()

        parameter_df = pd.DataFrame(
            list(parameters.items()),
            columns=["Parameter", "Value"]
        )

        st.dataframe(
            parameter_df,
            use_container_width=True,
            hide_index=True
        )

    st.markdown("---")

    st.subheader("Training Features")

    if MODEL_FEATURES is not None:

        st.write(
            "The following features were detected "
            "inside the saved model:"
        )

        st.dataframe(
            pd.DataFrame({
                "Feature": list(MODEL_FEATURES)
            }),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "Feature names are not stored inside this model. "
            "Input feature order must match the training order."
        )

    st.markdown("---")

    st.info("""
    Model evaluation metrics such as Accuracy, Precision,
    Recall and F1 Score should be calculated using an
    independent test dataset.

    Model probability is not a medically calibrated
    estimate of an individual's actual disease risk.
    """)


# =====================================================
# TAB 3: ABOUT PROJECT
# =====================================================

with tab3:

    st.header("ℹ️ About Heart Disease Prediction AI")

    st.write("""
    This project uses Machine Learning to predict
    heart disease based on patient health information.
    """)

    st.subheader("Project Pipeline")

    st.markdown("""
    1. Dataset Collection
    2. Data Cleaning
    3. Exploratory Data Analysis (EDA)
    4. Feature Engineering
    5. Model Training
    6. Model Evaluation
    7. Model Deployment using Streamlit
    """)

    st.subheader("Technologies Used")

    st.write("""
    - Python
    - Pandas
    - Scikit-Learn
    - Joblib
    - Plotly
    - Streamlit
    """)

    st.subheader("Current Model")

    st.write(MODEL_NAME)


# =====================================================
# 13. ANIMATED FOOTER
# =====================================================

footer_html = """
<div class="credit-card">

    <div class="developer-icon">
        👨‍💻
    </div>

    <div class="developer-label">
        DEVELOPED BY
    </div>

    <div class="line"></div>

    <div class="name">
        AMR MAHMOUD
    </div>

    <div class="role">
        ⚙️ Mechatronics Engineer
    </div>

    <div class="tag">
        🤖 Artificial Intelligence • Machine Learning • Deep Learning
    </div>

    <div class="tag">
        👁️ Computer Vision • NLP • Streamlit • Python
    </div>

    <div class="footerText">
        ❤️ Crafted with Passion & Innovation ❤️
        <br><br>
        © 2026 Heart Disease Prediction AI
    </div>

</div>
"""

st.html(footer_html)
