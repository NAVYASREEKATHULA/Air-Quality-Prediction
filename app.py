
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Load model and features
model = joblib.load("aqi_model.pkl")
features = joblib.load("aqi_features.pkl")

# Load dataset
df = pd.read_csv("city_day.csv")
df["Date"] = pd.to_datetime(df["Date"])

# Dashboard title
st.set_page_config(page_title="Air Quality Prediction", layout="wide")

st.title("🌍 Air Quality Analysis and AQI Prediction")
st.write("Analyze pollution levels and predict Air Quality Index using Machine Learning.")

# Sidebar
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    ["Overview", "City Analysis", "AQI Trends",
     "Pollutant Correlation", "AQI Prediction"]
)

# Overview
if page == "Overview":

    st.header("Air Quality Overview")

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Records", len(df))
    c2.metric("Number of Cities", df["City"].nunique())
    c3.metric("Average AQI", round(df["AQI"].mean(), 2))

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10))

# City Analysis
elif page == "City Analysis":

    st.header("City-wise AQI Analysis")

    city = st.selectbox("Select City", sorted(df["City"].dropna().unique()))

    city_data = df[df["City"] == city]

    st.metric("Average AQI", round(city_data["AQI"].mean(), 2))

    st.line_chart(
        city_data.set_index("Date")["AQI"].sort_index()
    )

# AQI Trends
elif page == "AQI Trends":

    st.header("Monthly and Yearly AQI Trends")

    df["Month"] = df["Date"].dt.month
    df["Year"] = df["Date"].dt.year

    monthly = df.groupby("Month")["AQI"].mean()
    yearly = df.groupby("Year")["AQI"].mean()

    st.subheader("Monthly Average AQI")
    st.line_chart(monthly)

    st.subheader("Yearly Average AQI")
    st.line_chart(yearly)

# Correlation
elif page == "Pollutant Correlation":

    st.header("Pollutant Correlation Heatmap")

    corr = df[features + ["AQI"]].corr()

    fig, ax = plt.subplots(figsize=(12, 8))

    sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax)

    st.pyplot(fig)

# AQI Prediction
elif page == "AQI Prediction":

    st.header("Predict Air Quality Index")

    st.write("Enter pollutant measurements below:")

    input_values = []

    for feature in features:

        value = st.number_input(
            f"{feature}",
            min_value=0.0,
            value=10.0
        )

        input_values.append(value)

    if st.button("Predict AQI"):

        input_df = pd.DataFrame(
            [input_values],
            columns=features
        )

        prediction = model.predict(input_df)[0]

        st.success(f"Predicted AQI: {prediction:.2f}")

        if prediction <= 50:
            st.info("Good Air Quality")
        elif prediction <= 100:
            st.info("Satisfactory Air Quality")
        elif prediction <= 200:
            st.warning("Moderate Air Quality")
        elif prediction <= 300:
            st.warning("Poor Air Quality")
        elif prediction <= 400:
            st.error("Very Poor Air Quality")
        else:
            st.error("Severe Air Quality")

