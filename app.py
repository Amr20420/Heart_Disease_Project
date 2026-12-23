
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Heart Disease Prediction AI",
    page_icon="❤️",
    layout="wide"
)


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
    background: linear-gradient(135deg,#080f20,#14264a,#080f20);
    color: white;
}

header[data-testid="stHeader"] {
    background: transparent;
}

h1,h2,h3,h4,p,label,span {
    color: white;
}

[data-testid="stSidebar"] {
    background: #101a30;
    border-right: 1px solid #263b60;
}

[data-testid="stMetric"] {
    background: linear-gradient(135deg,#172a49,#1e3a5f);
    padding: 22px;
    border-radius: 18px;
    border: 1px solid #315477;
    box-shadow: 0 5px 20px rgba(0,0,0,.2);
}

[data-testid="stMetricValue"] {
    color: #38bdf8;
}

.stButton > button {
    width: 100%;
    height: 55px;
    border-radius: 14px;
    border: none;
    color: white;
    font-size: 18px;
    font-weight: bold;
    background: linear-gradient(90deg,#2563eb,#06b6d4);
    transition: .3s;
}

.stButton > button:hover {
    transform: translateY(-3px);
    box-shadow: 0 0 25px #06b6d4;
}

.stTabs [data-baseweb="tab"] {
    color: white;
    font-size: 17px;
}

.stTabs [aria-selected="true"] {
    color: #38bdf8 !important;
}

[data-testid="stSelectbox"],
[data-testid="stNumberInput"] {
    background: transparent;
}

hr {
    border-color: #334155;
}

@keyframes gradientMove {
    0% {background-position: 0% 50%;}
    50% {background-position: 100% 50%;}
    100% {background-position: 0% 50%;}
}

@keyframes floatCard {
    0%,100% {transform: translateY(0);}
    50% {transform: translateY(-8px);}
}

@keyframes glow {
    0%,100% {box-shadow: 0 0 20px rgba(56,189,248,.2);}
    50% {box-shadow: 0 0 45px rgba(56,189,248,.6);}
}

@keyframes textGlow {
    0%,100% {text-shadow: 0 0 10px #38bdf8;}
    50% {text-shadow: 0 0 30px #38bdf8,0 0 45px #2563eb;}
}

@media(max-width:768px) {
    .hero-title {
        font-size: 28px !important;
    }

    .developer-name {
        font-size: 32px !important;
        letter-spacing: 2px !important;
    }

    .developer-role {
        font-size: 19px !important;
    }

    .credit-card {
        padding: 30px 15px !important;
    }
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 4. LOAD MODEL
# =====================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


try:
    model = load_model()

    MODEL_NAME = type(model).__name__

    MODEL_FEATURES = getattr(
        model, "feature_names_in_", None
    )

except Exception as e:
    st.error("Unable to load model.")
    st.exception(e)
    st.stop()


# =====================================================
# 5. SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("""
    <h1 style="text-align:center;color:#38bdf8;">
    ❤️ Heart AI
    </h1>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.subheader("About Project")

    st.write(
        "AI-powered heart disease prediction "
        "using Machine Learning."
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
# 6. HERO HEADER
# =====================================================


hero_html = """
<style>
.hero-container {
    padding: 50px 20px;
    text-align: center;
    border-radius: 25px;
    background: linear-gradient(120deg,#1d4ed8,#0891b2,#7c3aed);
    background-size: 200% 200%;
    animation: gradientMove 6s ease infinite;
    box-shadow: 0 0 35px rgba(6,182,212,.3);
    margin-bottom: 25px;
}

.hero-container .hero-title {
    color: white;
    font-size: 42px;
    font-weight: 900;
    margin-bottom: 18px;
}

.hero-container .hero-subtitle {
    color: #e0f2fe;
    font-size: 18px;
    margin: 8px 0;
}

@keyframes gradientMove {
    0% {background-position: 0% 50%;}
    50% {background-position: 100% 50%;}
    100% {background-position: 0% 50%;}
}
</style>

<div class="hero-container">
    <h1 class="hero-title">
        ❤️ Heart Disease Prediction AI
    </h1>

    <p class="hero-subtitle">
        Machine Learning Based Clinical Decision Support System
    </p>

    <p class="hero-subtitle">
        Predict Heart Disease Risk with Artificial Intelligence
    </p>
</div>
"""

st.html(hero_html)

st.write("")

# =====================================================
# 7. APPLICATION TABS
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

    st.write("Enter patient medical information below.")

    col1, col2 = st.columns(2)

    with col1:

        age = st.number_input(
            "Age", 20, 100, 50
        )

        sex = st.selectbox(
            "Sex", ["Female", "Male"]
        )

        trestbps = st.number_input(
            "Resting Blood Pressure", 80, 250, 120
        )

        chol = st.number_input(
            "Cholesterol", 100, 600, 200
        )

        fbs = st.selectbox(
            "Fasting Blood Sugar > 120", [0, 1]
        )

        thalach = st.number_input(
            "Maximum Heart Rate", 60, 220, 150
        )

    with col2:

        exang = st.selectbox(
            "Exercise Induced Angina", [0, 1]
        )

        oldpeak = st.number_input(
            "Old Peak", 0.0, 10.0, 1.0
        )

        ca = st.selectbox(
            "Number of Major Vessels", [0, 1, 2, 3]
        )

        cp = st.selectbox(
            "Chest Pain Type", [0, 1, 2, 3]
        )

        restecg = st.selectbox(
            "Rest ECG", [0, 1, 2]
        )

        slope = st.selectbox(
            "Slope", [0, 1, 2]
        )

        thal = st.selectbox(
            "Thal", [0, 1, 2, 3]
        )

    st.markdown("---")


    # =================================================
    # 8. PREDICTION
    # =================================================

    if st.button("🔍 Analyze Patient & Predict"):

        # One-Hot Encoding

        input_values = {

            "cp_1": int(cp == 1),
            "cp_2": int(cp == 2),
            "cp_3": int(cp == 3),

            "restecg_1": int(restecg == 1),
            "restecg_2": int(restecg == 2),

            "slope_1": int(slope == 1),
            "slope_2": int(slope == 2),

            "thal_1": int(thal == 1),
            "thal_2": int(thal == 2),
            "thal_3": int(thal == 3)
        }

        # Feature Engineering

        chol_bp_ratio = chol / trestbps

        heart_rate_age_ratio = thalach / age

        # Prepare Input

        input_data = pd.DataFrame([{

            "age": age,
            "sex": int(sex == "Male"),
            "trestbps": trestbps,
            "chol": chol,
            "fbs": fbs,
            "thalach": thalach,
            "exang": exang,
            "oldpeak": oldpeak,
            "ca": ca,

            **input_values,

            "chol_bp_ratio": chol_bp_ratio,
            "heart_rate_age_ratio": heart_rate_age_ratio

        }])

        try:

            # Match Training Feature Order

            if MODEL_FEATURES is not None:

                expected_features = list(MODEL_FEATURES)

                missing = [
                    f for f in expected_features
                    if f not in input_data.columns
                ]

                if missing:
                    raise ValueError(
                        f"Missing features: {missing}"
                    )

                input_data = input_data[expected_features]

            elif hasattr(model, "n_features_in_"):

                if input_data.shape[1] != model.n_features_in_:
                    raise ValueError("Incorrect feature count.")

            # Model Prediction

            with st.spinner("Analyzing Patient Data..."):

                prediction = model.predict(input_data)

                if not hasattr(model, "predict_proba"):
                    raise AttributeError(
                        "Model does not support predict_proba."
                    )

                probability = model.predict_proba(input_data)

                classes = list(model.classes_)

                if 0 not in classes or 1 not in classes:
                    raise ValueError("Expected classes 0 and 1.")

                heart_probability = (
                    probability[0][classes.index(1)] * 100
                )

                healthy_probability = (
                    probability[0][classes.index(0)] * 100
                )

        except Exception as e:

            st.error("Prediction failed.")
            st.exception(e)
            st.stop()


        # =================================================
        # 9. RESULTS
        # =================================================

        st.markdown("---")

        st.header("📊 Prediction Results")

        c1, c2 = st.columns(2)

        c1.metric(
            "Healthy",
            f"{healthy_probability:.2f}%"
        )

        c2.metric(
            "Heart Disease",
            f"{heart_probability:.2f}%"
        )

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

        st.info(
            "This is an educational machine learning prediction, "
            "not a medical diagnosis."
        )


        # GAUGE CHART

        st.subheader("❤️ Heart Disease Prediction Gauge")

        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=heart_probability,
                number={"suffix": "%"},
                title={"text": "Model Predicted Probability"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#06b6d4"},
                    "steps": [
                        {"range": [0, 30], "color": "#14532d"},
                        {"range": [30, 70], "color": "#854d0e"},
                        {"range": [70, 100], "color": "#7f1d1d"}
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


        # PIE CHART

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


        # RADAR CHART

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


        # BAR CHART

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


        # PATIENT SUMMARY

        st.subheader("👤 Patient Summary")

        s1, s2, s3, s4 = st.columns(4)

        s1.metric("Age", age)
        s2.metric("Heart Rate", thalach)
        s3.metric("Blood Pressure", trestbps)
        s4.metric("Cholesterol", chol)


        # HEALTH RECOMMENDATIONS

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

    st.success(f"Currently Loaded Model: {MODEL_NAME}")

    c1, c2, c3 = st.columns(3)

    c1.metric("Algorithm", MODEL_NAME)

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

        st.dataframe(
            pd.DataFrame({
                "Feature": list(MODEL_FEATURES)
            }),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "Feature names are not stored inside this model."
        )

    st.info("""
    Accuracy, Precision, Recall and F1 Score should be
    calculated using an independent test dataset.

    Model probability is not a medically calibrated
    estimate of actual individual disease risk.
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
# 10. ANIMATED FOOTER
# =====================================================

st.markdown("""

<style>

@keyframes floatCard{

0%{transform:translateY(0px);}
50%{transform:translateY(-10px);}
100%{transform:translateY(0px);}

}

@keyframes glow{

0%{box-shadow:0 0 20px rgba(56,189,248,.25);}
50%{box-shadow:0 0 45px rgba(56,189,248,.75);}
100%{box-shadow:0 0 20px rgba(56,189,248,.25);}

}

@keyframes textGlow{

0%{
text-shadow:
0 0 10px #38BDF8,
0 0 20px #2563EB;
}

50%{
text-shadow:
0 0 20px white,
0 0 45px #38BDF8,
0 0 70px #2563EB;
}

100%{
text-shadow:
0 0 10px #38BDF8,
0 0 20px #2563EB;
}

}

.credit-card{

margin-top:80px;

padding:60px;

border-radius:35px;

background:rgba(255,255,255,.08);

backdrop-filter:blur(25px);

-webkit-backdrop-filter:blur(25px);

border:1px solid rgba(255,255,255,.18);

animation:
floatCard 6s ease-in-out infinite,
glow 4s infinite;

text-align:center;

overflow:hidden;

position:relative;

}

.credit-card::before{

content:"";

position:absolute;

width:350px;

height:350px;

background:#38BDF8;

opacity:.18;

filter:blur(90px);

top:-180px;

right:-120px;

border-radius:50%;

}

.credit-card::after{

content:"";

position:absolute;

width:280px;

height:280px;

background:#2563EB;

opacity:.15;

filter:blur(80px);

bottom:-140px;

left:-120px;

border-radius:50%;

}

.name{

font-size:62px;

font-weight:900;

letter-spacing:5px;

color:white;

animation:textGlow 3s infinite;

margin-bottom:10px;

}

.role{

font-size:28px;

font-weight:600;

color:#E2E8F0;

}

.tag{

margin-top:25px;

font-size:22px;

color:white;

letter-spacing:2px;

}

.line{

width:220px;

height:4px;

margin:auto;

margin-top:20px;

margin-bottom:25px;

background:linear-gradient(90deg,#38BDF8,#2563EB,#06B6D4);

border-radius:20px;

}

.footerText{

font-size:18px;

color:#CBD5E1;

margin-top:25px;

}

</style>

<div class="credit-card">

<div style="font-size:70px;">
👨‍💻
</div>

<div style="font-size:22px;color:#94A3B8;letter-spacing:3px;">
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

© 2026 FitAI Coach


<div class="footer-text">
        ❤️ Crafted with Passion & Innovation ❤️
        <br><br>
        © 2026 Heart Disease Prediction AI
</div>


""", unsafe_allow_html=True)


