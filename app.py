import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier

# --------------------
# PAGE SETTINGS
# --------------------
st.set_page_config(
    page_title="Project Risk Prediction Tool",
    page_icon="📊",
    layout="wide"
)

# --------------------
# LOGIN PAGE
# --------------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:

    st.title("🔐 Project Risk Prediction Tool")

    st.write("Please login to continue")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):

        if username == "admin" and password == "1234":
            st.session_state.logged_in = True
            st.rerun()

        else:
            st.error("Invalid Username or Password")

    st.stop()

# --------------------
# LOAD DATA
# --------------------
data = pd.read_csv("project_data.csv")

# Clean column names
data.columns = data.columns.str.strip()

# --------------------
# FEATURES & TARGET
# --------------------
X = data[[
    "Estimated_Duration",
    "Team_Size",
    "Complexity",
    "Priority"
]]

y = data["Delayed"]

# --------------------
# TRAIN MODEL
# --------------------
model = DecisionTreeClassifier(
    random_state=42
)

model.fit(X, y)

# --------------------
# DASHBOARD HEADER
# --------------------
st.title("📊 AI Project Risk Prediction Dashboard")

st.markdown("---")

# --------------------
# DATASET PREVIEW
# --------------------
st.subheader("📋 Project Dataset")

st.dataframe(data.head(20))

# --------------------
# METRICS
# --------------------
col1, col2, col3 = st.columns(3)

total_tasks = len(data)
delayed_tasks = int(data["Delayed"].sum())
on_time_tasks = total_tasks - delayed_tasks

with col1:
    st.metric("Total Tasks", total_tasks)

with col2:
    st.metric("Delayed Tasks", delayed_tasks)

with col3:
    st.metric("On-Time Tasks", on_time_tasks)

# --------------------
# CHARTS
# --------------------
st.subheader("📈 Delay Analysis")

col1, col2 = st.columns(2)

with col1:

    fig1, ax1 = plt.subplots()

    data["Delayed"].value_counts().plot(
        kind="pie",
        autopct="%1.1f%%",
        ax=ax1
    )

    ax1.set_ylabel("")
    ax1.set_title("Delayed vs On-Time Tasks")

    st.pyplot(fig1)

with col2:

    fig2, ax2 = plt.subplots()

    data["Complexity"].value_counts().sort_index().plot(
        kind="bar",
        ax=ax2
    )

    ax2.set_title("Tasks by Complexity")
    ax2.set_xlabel("Complexity")
    ax2.set_ylabel("Number of Tasks")

    st.pyplot(fig2)

# --------------------
# PREDICTION SECTION
# --------------------
st.markdown("---")
st.subheader("🤖 Predict Task Risk")

estimated_duration = st.number_input(
    "Estimated Duration",
    min_value=1,
    value=5
)

team_size = st.number_input(
    "Team Size",
    min_value=1,
    value=3
)

complexity = st.selectbox(
    "Complexity",
    [1, 2, 3]
)

priority = st.selectbox(
    "Priority",
    [1, 2, 3]
)

if st.button("Predict Risk"):

    new_task = [[
        estimated_duration,
        team_size,
        complexity,
        priority
    ]]

    prediction = model.predict(new_task)

    probability = model.predict_proba(new_task)

    risk_score = probability[0][1] * 100

    st.subheader("Prediction Result")

    st.write(f"### Risk Score: {risk_score:.2f}%")

    if risk_score < 30:
        st.success("🟢 LOW RISK")

    elif risk_score < 70:
        st.warning("🟡 MEDIUM RISK")

    else:
        st.error("🔴 HIGH RISK")

# --------------------
# FOOTER
# --------------------
st.markdown("---")
st.caption(
    "AI-Based Project Risk Prediction Tool | Final Year Project"
)