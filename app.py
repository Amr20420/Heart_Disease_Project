import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go


# =========================
# Page Configuration
# =========================

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

st.markdown("""
<link rel="stylesheet"
href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.2/css/all.min.css">

<style>

.icon-red{
color:#ff4b4b;
font-size:35px;
margin-right:10px;
}

.icon-blue{
color:#2196F3;
font-size:35px;
margin-right:10px;
}

.icon-green{
color:#00C853;
font-size:35px;
margin-right:10px;
}

.icon-orange{
color:#FF9800;
font-size:35px;
margin-right:10px;
}

.title{
font-size:40px;
font-weight:bold;
color:#E63946;
}

.subtitle{
font-size:28px;
font-weight:bold;
color:#1D3557;
}

</style>
""", unsafe_allow_html=True)
# =========================
# CSS Styling
# =========================

st.markdown("""
<style>

.stApp{
background:#0f172a;
}

h1,h2,h3,h4{
color:white;
}

p,label{
color:white;
}

[data-testid="stSidebar"]{
background:#1e293b;
}

[data-testid="metric-container"]{
background:#1e293b;
border-radius:15px;
padding:15px;
border:1px solid #334155;
}

.stButton>button{
width:100%;
height:55px;
border-radius:12px;
border:none;
background:linear-gradient(90deg,#2563eb,#06b6d4);
color:white;
font-size:20px;
font-weight:bold;
transition:0.3s;
}

.stButton>button:hover{
transform:scale(1.03);
background:linear-gradient(90deg,#1d4ed8,#0891b2);
}

div[data-testid="stMetric"]{
background:#1e293b;
padding:20px;
border-radius:15px;
}

</style>
""",unsafe_allow_html=True)



# =========================
# Load Model
# =========================

model = joblib.load(
    "heart_model.pkl"
)



# =========================
# Sidebar
# =========================

with st.sidebar:

    st.markdown("""
<link rel="stylesheet"
href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.2/css/all.min.css">

<style>

.icon-red{
color:#ff4b4b;
font-size:35px;
margin-right:10px;
}

.icon-blue{
color:#2196F3;
font-size:35px;
margin-right:10px;
}

.icon-green{
color:#00C853;
font-size:35px;
margin-right:10px;
}

.icon-orange{
color:#FF9800;
font-size:35px;
margin-right:10px;
}

.title{
font-size:40px;
font-weight:bold;
color:#E63946;
}

.subtitle{
font-size:28px;
font-weight:bold;
color:#1D3557;
}

</style>
""", unsafe_allow_html=True)
    st.title("❤️ Heart AI")


    st.write(
    """
    ### About Project

    AI system that predicts
    heart disease risk using
    Machine Learning.
    """
    )


    st.divider()


    st.success(
        "Model: Decision Tree Classifier"
    )


    st.info(
        "Dataset: Heart Disease Dataset"
    )


    st.write(
    """
    ### Main Features

    - Age
    - Blood Pressure
    - Cholesterol
    - Heart Rate
    - ECG
    - Chest Pain
    - Thalassemia

    """
    )



# =========================
# Header
# =========================
st.markdown("""
<link rel="stylesheet"
href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.2/css/all.min.css">

<style>

.icon-red{
color:#ff4b4b;
font-size:35px;
margin-right:10px;
}

.icon-blue{
color:#2196F3;
font-size:35px;
margin-right:10px;
}

.icon-green{
color:#00C853;
font-size:35px;
margin-right:10px;
}

.icon-orange{
color:#FF9800;
font-size:35px;
margin-right:10px;
}

.title{
font-size:40px;
font-weight:bold;
color:#E63946;
}

.subtitle{
font-size:28px;
font-weight:bold;
color:#1D3557;
}

</style>
""", unsafe_allow_html=True)
st.markdown(
"<h1>❤️ Heart Disease Prediction System</h1>",
unsafe_allow_html=True
)


st.image(
"https://cdn-icons-png.flaticon.com/512/2966/2966486.png",
width=120
)
st.markdown("""
<link rel="stylesheet"
href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.2/css/all.min.css">

<style>

.icon-red{
color:#ff4b4b;
font-size:35px;
margin-right:10px;
}

.icon-blue{
color:#2196F3;
font-size:35px;
margin-right:10px;
}

.icon-green{
color:#00C853;
font-size:35px;
margin-right:10px;
}

.icon-orange{
color:#FF9800;
font-size:35px;
margin-right:10px;
}

.title{
font-size:40px;
font-weight:bold;
color:#E63946;
}

.subtitle{
font-size:28px;
font-weight:bold;
color:#1D3557;
}

</style>
""", unsafe_allow_html=True)
st.markdown("""

<div style="
padding:30px;
border-radius:20px;
background:linear-gradient(90deg,#2563eb,#06b6d4);
text-align:center;
">

<h1 style="color:white;">
❤️ Heart Disease Prediction AI
</h1>

<h3 style="color:white;">
Machine Learning Based Clinical Decision Support System
</h3>

<p style="color:white;font-size:20px;">

Predict Heart Disease Risk with Artificial Intelligence

</p>

</div>

""",unsafe_allow_html=True)

m1,m2,m3,m4=st.columns(4)

m1.metric("Dataset","1025")
m2.metric("Features","21")
m3.metric("Accuracy","92.5%")
m4.metric("Algorithm","Decision Tree")

# =========================
# Tabs
# =========================

tab1, tab2, tab3 = st.tabs(
[
"🔍 Prediction",
"📊 Model Performance",
"ℹ️ About"
]
)



# ==========================================================
# TAB 1 Prediction
# ==========================================================


with tab1:


    st.markdown("""
<h3 class="subtitle">
<i class="fa-solid fa-user-doctor icon-orange"></i>
Enter Patient Information
</h3>
""", unsafe_allow_html=True)


    col1,col2 = st.columns(2)



    with col1:


        age = st.number_input(
            "Age",
            20,
            100,
            50
        )


        sex = st.selectbox(
            "Sex",
            ["Female","Male"]
        )


        trestbps = st.number_input(
            "Resting Blood Pressure",
            80,
            250,
            120
        )


        chol = st.number_input(
            "Cholesterol",
            100,
            600,
            200
        )


        fbs = st.selectbox(
            "Fasting Blood Sugar >120",
            [0,1]
        )


        thalach = st.number_input(
            "Maximum Heart Rate",
            60,
            220,
            150
        )




    with col2:


        exang = st.selectbox(
            "Exercise Induced Angina",
            [0,1]
        )


        oldpeak = st.number_input(
            "Old Peak",
            0.0,
            10.0,
            1.0
        )


        ca = st.selectbox(
            "Number of Major Vessels",
            [0,1,2,3]
        )


        cp = st.selectbox(
            "Chest Pain Type",
            [0,1,2,3]
        )


        restecg = st.selectbox(
            "Rest ECG",
            [0,1,2]
        )


        slope = st.selectbox(
            "Slope",
            [0,1,2]
        )


        thal = st.selectbox(
            "Thal",
            [0,1,2,3]
        )



    st.divider()



    if st.button(
        "🔍 Predict"
    ):



        # Encoding


        cp_1 = 1 if cp==1 else 0
        cp_2 = 1 if cp==2 else 0
        cp_3 = 1 if cp==3 else 0


        restecg_1 = 1 if restecg==1 else 0
        restecg_2 = 1 if restecg==2 else 0


        slope_1 = 1 if slope==1 else 0
        slope_2 = 1 if slope==2 else 0


        thal_1 = 1 if thal==1 else 0
        thal_2 = 1 if thal==2 else 0
        thal_3 = 1 if thal==3 else 0



        # Feature Engineering


        chol_bp_ratio = chol / trestbps

        heart_rate_age_ratio = thalach / age



# =========================
# Prepare Input Data
# =========================

patient_data = {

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

}

input_data = pd.DataFrame([{

        'age':age,
        'sex':1 if sex=="Male" else 0,
        'trestbps':trestbps,
        'chol':chol,
        'fbs':fbs,
        'thalach':thalach,
        'exang':exang,
        'oldpeak':oldpeak,
        'ca':ca,

        'cp_1':cp_1,
        'cp_2':cp_2,
        'cp_3':cp_3,

        'restecg_1':restecg_1,
        'restecg_2':restecg_2,

        'slope_1':slope_1,
        'slope_2':slope_2,

        'thal_1':thal_1,
        'thal_2':thal_2,
        'thal_3':thal_3,

        'chol_bp_ratio':chol_bp_ratio,

        'heart_rate_age_ratio':
        heart_rate_age_ratio

        }])



with st.spinner("Analyzing Patient Data..."):
            prediction = model.predict(input_data)
            probability = model.predict_proba(input_data)


            heart_probability = probability[0][1]*100

            healthy_probability = probability[0][0]*100

            progress=st.progress(0)

for i in range(100):
        progress.progress(i+1)


        # Probability Cards


        st.subheader(
            "Prediction Probability"
        )


        c1,c2 = st.columns(2)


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

        if heart_probability<30:

            st.success("🟢 Low Risk")

        elif heart_probability<70:

            st.warning("🟡 Medium Risk")

        else:

            st.error("🔴 High Risk")

        # Gauge Chart


        fig = go.Figure(

        go.Indicator(

        mode="gauge+number",

        value=heart_probability,

        title={
            "text":"Heart Disease Risk %"
        },

        gauge={

            "axis":{
                "range":[0,100]
            }

        }

        ))


        st.plotly_chart(
            fig,
            use_container_width=True,
            key="gauge_chart"
        )

        pie=px.pie(

        values=[
        healthy_probability,
        heart_probability
        ] ,

        names=[
        "Healthy",
        "Heart Disease"
        ],

        hole=0.6,

        title="Prediction Probability"

        )

        st.plotly_chart(
            pie,
            use_container_width=True,
            key="pie_chart"
        )

        radar=go.Figure()

        radar.add_trace(

        go.Scatterpolar(

        r=[age,thalach,chol,trestbps],

        theta=[
        'Age',
        'Heart Rate',
        'Cholesterol',
        'Blood Pressure'
        ],

        fill='toself'

        )

        )

        st.plotly_chart(
            radar,
            use_container_width=True,
            key="radar_chart"
        )   
        # Patient Chart


        chart = pd.DataFrame({

        "Feature":[
        "Age",
        "Heart Rate",
        "Cholesterol",
        "Blood Pressure"
        ],


        "Value":[
        age,
        thalach,
        chol,
        trestbps
        ]

        })



        fig2 = px.bar(

            chart,

            x="Feature",

            y="Value",

            title="Patient Health Indicators"

        )


        
        st.plotly_chart(
        fig2,
        use_container_width=True,
        key="bar_chart"
        )

        st.info(f"""

        ### Patient Summary

        👤 Age : {age}

        ❤️ Heart Rate : {thalach}

        🩸 Blood Pressure : {trestbps}

        🧪 Cholesterol : {chol}

        """)

        # Result


        if prediction[0]==1:

            risk_level="High"

            if heart_probability<30:
                risk_level="Low"

            elif heart_probability<70:
                risk_level="Medium"

            st.metric(
            "Risk Level",
            risk_level
            )
            st.error(
            "⚠️ High Risk of Heart Disease"
            )


            st.warning(
            "Consult a cardiologist for further evaluation."
            )


        else:


            st.success(
            "✅ Low Risk of Heart Disease"
            )


            st.balloons()

st.subheader("❤️ Health Recommendations")
st.markdown("""
<link rel="stylesheet"
href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.2/css/all.min.css">

<style>

.icon-red{
color:#ff4b4b;
font-size:35px;
margin-right:10px;
}

.icon-blue{
color:#2196F3;
font-size:35px;
margin-right:10px;
}

.icon-green{
color:#00C853;
font-size:35px;
margin-right:10px;
}

.icon-orange{
color:#FF9800;
font-size:35px;
margin-right:10px;
}

.title{
font-size:40px;
font-weight:bold;
color:#E63946;
}

.subtitle{
font-size:28px;
font-weight:bold;
color:#1D3557;
}

</style>
""", unsafe_allow_html=True)
st.markdown("""

- 🚶 Walk 30 minutes daily

- 🥗 Eat healthy food

- 🚭 Stop Smoking

- 🧂 Reduce Salt

- 💤 Sleep 8 Hours

- 💧 Drink Water

- 🩺 Regular Medical Checkup

""")

# ==========================================================
# TAB 2 Performance
# ==========================================================


with tab2:


    st.markdown("""
<h2 class="subtitle">
<i class="fa-solid fa-chart-line icon-blue"></i>
Model Performance
</h2>
""", unsafe_allow_html=True)


    c1,c2,c3 = st.columns(3)


    c1.metric(
        "Model",
        "Decision Tree"
    )


    c2.metric(
        "Accuracy",
        "88%"
    )


    c3.metric(
        "F1 Score",
        "87%"
    )



    st.info(
    """
    Decision Tree was selected
    after comparing several ML models:

    - KNN
    - SVM
    - Logistic Regression
    - Decision Tree

    """
    )



# ==========================================================
# TAB 3 About
# ==========================================================


with tab3:


    st.markdown("""
<h2 class="subtitle">
<i class="fa-solid fa-circle-info icon-green"></i>
About Project
</h2>
""", unsafe_allow_html=True)


    st.write(
    """
    This project applies Machine Learning
    techniques to predict heart disease.

    Pipeline:

    Dataset
    ↓
    Data Cleaning
    ↓
    EDA
    ↓
    Feature Engineering
    ↓
    Model Training
    ↓
    Deployment using Streamlit


    Developed using:

    Python
    Scikit-Learn
    Streamlit

    """
    )



st.divider()
st.markdown("""
<link rel="stylesheet"
href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.2/css/all.min.css">

<style>

.icon-red{
color:#ff4b4b;
font-size:35px;
margin-right:10px;
}

.icon-blue{
color:#2196F3;
font-size:35px;
margin-right:10px;
}

.icon-green{
color:#00C853;
font-size:35px;
margin-right:10px;
}

.icon-orange{
color:#FF9800;
font-size:35px;
margin-right:10px;
}

.title{
font-size:40px;
font-weight:bold;
color:#E63946;
}

.subtitle{
font-size:28px;
font-weight:bold;
color:#1D3557;
}

</style>
""", unsafe_allow_html=True)
st.markdown("---")

st.markdown("""

<center>

<h4>
❤️ Heart Disease Prediction System
</h4>

Developed By

<b>Amr Mahmoud</b>

<br><br>

Python • Streamlit • Plotly • Scikit-Learn

</center>

""",unsafe_allow_html=True)
st.caption(
"Developed by Amr Mahmoud ❤️"
)
