import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import os

# -------------------------------
# LOAD MODEL (CORRECT PATH)
# -------------------------------
base_path = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))

model_path = os.path.join(base_path, "models", "model.pkl")
vectorizer_path = os.path.join(base_path, "models", "vectorizer.pkl")

model = joblib.load(model_path)
vectorizer = joblib.load(vectorizer_path)

# -------------------------------
# PAGE SETTINGS
# -------------------------------
st.set_page_config(page_title="Sentiment Dashboard", layout="wide")

st.title("📊 Social Media Sentiment Analysis Dashboard")

# -------------------------------
# SINGLE TEXT ANALYSIS
# -------------------------------
st.subheader("🔹 Analyze Single Text")

text = st.text_area("Enter your text here:")

if st.button("Analyze Sentiment"):
    if text.strip() != "":
        vec = vectorizer.transform([text])
        pred = model.predict(vec)[0]
        st.success(f"Predicted Sentiment: {pred}")
    else:
        st.warning("Please enter some text")

# -------------------------------
# DEMO DATA (NO CSV NEEDED)
# -------------------------------
st.subheader("🔹 Demo Dataset (No CSV needed)")

if st.button("Run Demo Analysis"):
    demo_data = pd.DataFrame({
        "text": [
            "I love this app",
            "This is terrible",
            "It is okay",
            "Amazing experience",
            "Worst service ever",
            "Not bad",
            "Very happy",
            "I hate this",
            "Average performance"
        ]
    })

    demo_data['prediction'] = model.predict(vectorizer.transform(demo_data['text']))

    st.write("### Demo Data")
    st.dataframe(demo_data)

    counts = demo_data['prediction'].value_counts().reset_index()
    counts.columns = ['Sentiment', 'Count']

    # Pie Chart
    fig_pie = px.pie(counts, names='Sentiment', values='Count', title='Sentiment Distribution')
    st.plotly_chart(fig_pie)

    # Bar Chart
    fig_bar = px.bar(counts, x='Sentiment', y='Count', title='Sentiment Count')
    st.plotly_chart(fig_bar)

# -------------------------------
# CSV UPLOAD ANALYSIS
# -------------------------------
st.subheader("🔹 Upload CSV for Bulk Analysis")

file = st.file_uploader("Upload CSV file with 'text' column")

if file is not None:
    data = pd.read_csv(file)

    if 'text' in data.columns:
        # Prediction
        data['prediction'] = model.predict(vectorizer.transform(data['text']))

        # Preview
        st.write("### Preview Data")
        st.dataframe(data.head())

        # Summary
        counts = data['prediction'].value_counts().reset_index()
        counts.columns = ['Sentiment', 'Count']

        st.subheader("📊 Sentiment Summary")
        st.write(counts)

        # Pie Chart
        fig_pie = px.pie(
            counts,
            names='Sentiment',
            values='Count',
            title='Sentiment Distribution'
        )
        st.plotly_chart(fig_pie)

        # Bar Chart
        fig_bar = px.bar(
            counts,
            x='Sentiment',
            y='Count',
            title='Sentiment Count'
        )
        st.plotly_chart(fig_bar)

        st.success("Analysis Completed Successfully ✅")

    else:
        st.error("CSV must contain a column named 'text'")