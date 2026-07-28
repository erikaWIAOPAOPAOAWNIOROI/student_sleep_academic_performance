import joblib
import streamlit as st
import pandas as pd
import numpy as np


# Load trained classification model
model = joblib.load("sleep_rf_model.pkl")

# Streamlit app
st.title("Impact of Sleep on Academics")

# Input options
# Replace these options with the actual categories used in your dataset
year_of_study = ['First year', 'Second year', 'Third year', 'Graduate student']
gender = ['Male', 'Female']

# User inputs
year_selected = st.selectbox(
    "Select Year of Study",
    year_of_study
)

gender_selected = st.selectbox(
    "Select Gender",
    gender
)

# Example sleep-related inputs
difficulty_sleep = st.selectbox(
    "How would you describe your stress levels related to academic workload?",
    [
        "No stress",
        "Low stress",
        "High stress",
        "Extremely high stress",
    ]
)

sleep_quality = st.selectbox(
    "How would you rate your sleep quality?",
    [
        "Very poor",
        "Poor",
        "Average",
        "Good",
        "Very good"
    ]
)

fatigue = st.selectbox(
    "How often do you feel fatigued during the day, affecting your ability to study or attend classes?",
    [
        "Rarely",
        "Sometimes",
        "Often",
        "Always"
    ]
)

caffeine = st.selectbox(
    "How often do you consume caffeine(coffee/energy drinks) to stay alert?",
    [
        "Rarely (1-2 times a week)",
        "Sometimes (3-4 times a week)",
        "Often (5-6 times a week)",
        "Every day"
    ]
)

# Predict button
if st.button("Predict Academic Impact"):

    # Create DataFrame using the same feature names
    df_input = pd.DataFrame({
        '1. What is your year of study?': [year_selected],
        '2. What is your gender?': [gender_selected],
        '14. How would you describe your stress levels related to academic workload?': [difficulty_sleep],
        '6. How would you rate the overall quality of your sleep?': [sleep_quality],
        '8. How often do you feel fatigued during the day, affecting your ability to study or attend classes?' : [fatigue],
        '12. How often do you consume caffeine (coffee, energy drinks) to stay awake or alert?' : [caffeine],
    })

    # One-hot encode categorical variables
    df_input = pd.get_dummies(
        df_input,
        columns=[
            '1. What is your year of study?',
            '2. What is your gender?',
            '14. How would you describe your stress levels related to academic workload?',
            '6. How would you rate the overall quality of your sleep?',
            '8. How often do you feel fatigued during the day, affecting your ability to study or attend classes?',
            '12. How often do you consume caffeine (coffee, energy drinks) to stay awake or alert?'

        ]
    )

    # Match the same columns used during model training
    df_input = df_input.reindex(
        columns=model.feature_names_in_,
        fill_value=0
    )

    # Make classification prediction
    prediction = model.predict(df_input)[0]

    # Display predicted class
    st.success(
        f"Predicted Academic Impact: {prediction}"
    )

with st.sidebar:
    st.header("Enter details")