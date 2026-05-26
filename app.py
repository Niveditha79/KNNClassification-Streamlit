import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

# Page config
st.set_page_config(
    page_title="Customer Churn Advisor",
    page_icon="💳",
    layout="wide"
)

# Custom Banking Theme CSS
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0f172a, #1e3a8a, #0f172a);
}
* {
    color: white !important;
    font-family: 'Segoe UI', sans-serif;
}
h1, h2, h3, h4 {
    color: white !important;
}
[data-testid="stSidebar"]{
    background: #0b1329;
}
div[data-testid="metric-container"] {
    background: rgba(255,255,255,0.08);
    padding: 15px;
    border-radius: 12px;
}
.stDataFrame {
    background-color: white !important;
    color: black !important;
}
.stDataFrame table {
    color: black !important;
}
.stButton > button {
    background: #2563eb;
    color: white !important;
    border-radius: 10px;
    padding: 8px 18px;
    border: none;
}
.stButton > button:hover {
    background: #1d4ed8;
}
.main-title{
    background: linear-gradient(90deg, #1e40af, #3b82f6);
    padding: 25px;
    border-radius: 18px;
    text-align: center;
    margin-bottom: 25px;
    box-shadow: 0px 10px 25px rgba(0,0,0,0.4);
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="main-title">
<h1>Customer Churn Prediction</h1>
<h3>K-Nearest Neighbors Banking Retention Dashboard</h3>
</div>
""", unsafe_allow_html=True)

# Load artifacts
try:
    model = pickle.load(open("models/knn_model.pkl", "rb"))
    scaler = pickle.load(open("models/scaler.pkl", "rb"))
except FileNotFoundError:
    st.error("Model artifacts not found. Please run model_training.py first to generate the pickle files.")
    st.stop()

# Load Dataset
try:
    df = pd.read_csv("data/Churn_Modelling.csv")
except FileNotFoundError:
    st.error("Dataset not found in data/Churn_Modelling.csv. Please place the file in the correct directory path.")
    st.stop()

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select Page",
    ["Dashboard", "EDA", "Model Evaluation", "Prediction"]
)

if page == "Dashboard":
    st.subheader("Dataset Overview")
    
    churn_rate = df["Exited"].mean() * 100
    
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Clients", df.shape[0])
    c2.metric("Features Investigated", df.shape[1] - 4) # Drops RowNumber, CustomerId, Surname, Exited
    c3.metric("Overall Churn Rate", f"{churn_rate:.2f}%")
    c4.metric("Retention Rate", f"{100 - churn_rate:.2f}%")

    st.subheader("Raw Data Preview")
    st.dataframe(df.head())

    st.subheader("Numerical Feature Metrics")
    st.dataframe(df.describe())

elif page == "EDA":
    st.subheader("Exploratory Data Analysis")
    tab1, tab2 = st.tabs(["Distributions", "Categorical Correlations"])

    with tab1:
        feature = st.selectbox("Select Numeric Feature", ["CreditScore", "Age", "Tenure", "Balance", "EstimatedSalary"])
        fig, ax = plt.subplots()
        ax.hist(df[df["Exited"] == 0][feature], bins=20, alpha=0.6, label="Retained", color="teal", edgecolor="black")
        ax.hist(df[df["Exited"] == 1][feature], bins=20, alpha=0.6, label="Exited", color="crimson", edgecolor="black")
        ax.set_title(f"{feature} Distribution by Churn Status")
        ax.legend()
        st.pyplot(fig)

    with tab2:
        cat_feature = st.selectbox("Select Categorical Feature", ["Geography", "Gender", "NumOfProducts", "HasCrCard", "IsActiveMember"])
        fig, ax = plt.subplots()
        pd.crosstab(df[cat_feature], df["Exited"]).plot(kind="bar", stacked=True, color=["teal", "crimson"], ax=ax)
        ax.set_title(f"{cat_feature} Churn Distribution")
        ax.set_ylabel("Customer Count")
        st.pyplot(fig)

elif page == "Model Evaluation":
    # Prepare data on the fly
    eval_df = df.drop(["RowNumber", "CustomerId", "Surname"], axis=1)
    eval_df = pd.get_dummies(eval_df, columns=["Geography", "Gender"], drop_first=True)
    
    for col in eval_df.columns:
        if eval_df[col].dtype == "bool":
            eval_df[col] = eval_df[col].astype(int)

    X = eval_df.drop("Exited", axis=1)
    y = eval_df["Exited"]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    X_test_scaled = scaler.transform(X_test)
    pred = model.predict(X_test_scaled)

    acc = accuracy_score(y_test, pred)
    prec = precision_score(y_test, pred)
    rec = recall_score(y_test, pred)
    f1 = f1_score(y_test, pred)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{acc:.3f}")
    c2.metric("Precision (Churn Class)", f"{prec:.3f}")
    c3.metric("Recall (Churn Class)", f"{rec:.3f}")
    c4.metric("F1-Score", f"{f1:.3f}")

    st.subheader("Confusion Matrix")
    fig, ax = plt.subplots()
    cm = confusion_matrix(y_test, pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Retained", "Exited"])
    disp.plot(ax=ax, cmap=plt.cm.Blues)
    st.pyplot(fig)

elif page == "Prediction":
    st.subheader("Evaluate Client Churn Risk")
    c1, c2 = st.columns(2)

    with c1:
        credit_score = st.slider("Credit Score", 300, 850, 650)
        geography = st.selectbox("Geography / Location", ["France", "Germany", "Spain"])
        gender = st.selectbox("Gender", ["Female", "Male"])
        age = st.slider("Age (Years)", 18, 100, 38)
        tenure = st.slider("Tenure (Years of Association)", 0, 10, 5)

    with c2:
        balance = st.number_input("Account Balance ($)", min_value=0.0, value=75000.0, step=1000.0)
        num_products = st.slider("Number of Bank Products Used", 1, 4, 1)
        has_card = st.selectbox("Has Active Credit Card?", ["No", "Yes"])
        is_active = st.selectbox("Is Active Bank Member?", ["No", "Yes"])
        salary = st.number_input("Estimated Salary ($)", min_value=0.0, value=100000.0, step=5000.0)

    # Process input mapping
    has_card_val = 1 if has_card == "Yes" else 0
    is_active_val = 1 if is_active == "Yes" else 0
    gender_male = 1 if gender == "Male" else 0
    
    geography_germany = 0
    geography_spain = 0
    if geography == "Germany":
        geography_germany = 1
    elif geography == "Spain":
        geography_spain = 1

    if st.button("Calculate Risk Profile"):
        # Make sure layout order exactly matches the order of features during scaler fit:
        # CreditScore, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary, Geography_Germany, Geography_Spain, Gender_Male
        input_vector = np.array([[
            credit_score, age, tenure, balance, num_products, 
            has_card_val, is_active_val, salary, 
            geography_germany, geography_spain, gender_male
        ]])

        scaled_vector = scaler.transform(input_vector)
        prediction = model.predict(scaled_vector)[0]
        probabilities = model.predict_proba(scaled_vector)[0]
        churn_risk_percent = probabilities[1] * 100

        if prediction == 1:
            bg_color = "linear-gradient(90deg, #b91c1c, #dc2626)"
            status_text = "HIGH RISK OF CHURN"
        else:
            bg_color = "linear-gradient(90deg, #047857, #10b981)"
            status_text = "LOW RISK (RETAINED)"

        st.markdown(f"""
        <div style="
            background: {bg_color};
            padding: 25px;
            border-radius: 20px;
            text-align: center;
            font-size: 28px;
            font-weight: bold;
            color: white;">
            Retention Risk: {status_text}<br>
            Estimated Churn Probability: {churn_risk_percent:.2f}%
        </div>
        """, unsafe_allow_html=True)
      