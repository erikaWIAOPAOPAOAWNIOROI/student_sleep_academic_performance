import joblib
import streamlit as st
import pandas as pd
import numpy as np

try:
    model = joblib.load("sleep_best_gs_rf_model.pkl")
except FileNotFoundError:
    st.error("Model file not found.")
    st.stop()

#title
st.title("Sleep & Academic Impact Predictor")

st.write("Answer the questions below to predict how your sleep habits may affect your academic performance.")

#sidebar
with st.sidebar:

    st.title("About")

    st.write("This web app predicts the impact of sleep on academic performance using a Random Forest machine learning model."
    )

    st.info("For educational purposes only.")

#features

st.subheader('Student Info')

c1, c2 = st.columns(2)
with c1:
    year_selected = st.selectbox(
        "Year of Study",
        ['First year', 'Second year', 'Third year', 'Graduate student']
    )
with c2:
    gender_selected = st.radio("Gender", ['Male', 'Female'])

st.divider()
st.subheader('Sleep Info')

c1, c2 = st.columns(2)
with c1:
    difficulty_sleep = st.selectbox(
        "Difficulty falling asleep at night",
        ["Never", 
         "Rarely (1-2 times a week)", 
         "Sometimes (3-4 times a week)",
         "Often (5-6 times a week)", 
         "Every night"
         ]
    )
    night_wake = st.selectbox(
        "Wake up during the night and struggle to fall back asleep",
        ["Never", 
         "Rarely (1-2 times a week)", 
         "Sometimes (3-4 times a week)",
         "Often (5-6 times a week)", 
         "Every night"
         ]
    )
    concentration = st.selectbox(
        "Difficulty concentrating due to lack of sleep",
        ["Never", 
         "Rarely", 
         "Sometimes", 
         "Often", 
         "Always"]
    )
    class_skip = st.selectbox(
        "Miss/skip classes due to sleep-related issues",
        ["Never", 
         "Rarely (1-2 times a month)", 
         "Sometimes (1-2 times a week)",
         "Often (3-4 times a week)", 
         "Always"
         ]
    )
with c2:
    sleep_quantity = st.selectbox(
        "Average hours of sleep per day",
        ["Less than 5 hours", 
         "6-7 hours", 
         "7-8 hours", 
         "More than 8 hours"]
    )
    sleep_quality = st.select_slider(
        "Overall sleep quality",
        ["Very poor", 
         "Poor", 
         "Average", 
         "Good", 
         "Very good"]
    )
    fatigue = st.selectbox(
        "Feel fatigued during the day, affecting studying/classes?",
        ["Never", 
         "Rarely", 
         "Sometimes", 
         "Often", 
         "Always"
         ]
    )
    electronic = st.selectbox(
        "Electronic devices use before sleep?",
        ["Never", 
         "Rarely (1-2 times a week)", 
         "Sometimes (3-4 times a week)",
         "Often (5-6 times a week)", 
         "Every night"
         ]
    )
st.divider()

st.subheader('Academic Info')

c1, c2 = st.columns(2)
with c1:
    stress_level = st.selectbox(
        "Stress levels related to academic workload",
        ["No stress", 
         "Low stress", 
         "High stress", 
         "Extremely high stress"
         ]
    )
with c2:
    academic_performance = st.selectbox(
        "Overall academic performance last semester",
        ["Poor", 
         "Below Average", 
         "Average", 
         "Good", 
         "Excellent"
         ]
    )

st.divider()
st.subheader('Lifestyle Info')

c1, c2 = st.columns(2)
with c1:
    caffeine = st.selectbox(
        "Caffeine consumption (coffee/energy drinks) to stay alert",
        ["Never", 
         "Rarely (1-2 times a week)", 
         "Sometimes (3-4 times a week)",
         "Often (5-6 times a week)", 
         "Every day"
         ]
    )
with c2:
    physical_activity = st.selectbox(
        "Physical activity / exercise frequency",
        ["Never or Rarely(1-2 times a week)", 
         "Sometimes (3-4 times a week)",
         "Often (5-6 times a week)", 
         "Every day"]
    )

##prediction 

predict_clicked = st.button("Predict Academic Impact")

if predict_clicked:
    df_input = pd.DataFrame({
        'Year of Study': [year_selected],
        'Gender': [gender_selected],
        'Difficulty in falling asleep': [difficulty_sleep],
        'Hours of sleep': [sleep_quantity],
        'Night waking and trouble falling back asleep': [night_wake],
        'Quality of sleep': [sleep_quality],
        'Difficulty concentration during lectures or studying because of lack of sleep': [concentration],
        'Fatigue during the day, affecting ability to study or attend classes': [fatigue],
        'Skipping classes due to sleep-related issues': [class_skip],
        'Device use before going to sleep': [electronic],
        'Academic stress related to academic workload': [stress_level],
        'Caffeine consumption to stay awake or alert': [caffeine],
        'Physical activity or exercise': [physical_activity],
        'Academic performance in the past semester': [academic_performance],
    })

    categorical_cols = [
        'Year of Study',
        'Gender',
        'Difficulty in falling asleep',
        'Hours of sleep',
        'Night waking and trouble falling back asleep',
        'Quality of sleep',
        'Difficulty concentration during lectures or studying because of lack of sleep',
        'Fatigue during the day, affecting ability to study or attend classes',
        'Skipping classes due to sleep-related issues',
        'Device use before going to sleep',
        'Academic stress related to academic workload',
        'Caffeine consumption to stay awake or alert',
        'Physical activity or exercise',
        'Academic performance in the past semester',
    ]


    df_encoded = pd.get_dummies(df_input, columns=categorical_cols)
    df_encoded = df_encoded.reindex(columns=model.feature_names_in_, fill_value=0)

    try:
        prediction = model.predict(df_encoded)[0] #if prediction fails

    except Exception:
        st.error("Prediction failed. Please try again.")
        st.stop()


    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(df_encoded)[0]
        confidence = max(proba) * 100


    if confidence:
        st.progress(confidence/100)
        st.write(f"Confidence: {confidence:.1f}%")

    #prediction displays

    if prediction == "Severe impact":
        st.error("Severe Impact")

    elif prediction == "Major impact":
        st.warning("Major Impact")

    else:
        st.success("Low to Moderate Impact")

    st.subheader("Prediction Probabilities")

    prob_df = pd.DataFrame({
        "Impact level": model.classes_,
        "Probability (%)": np.round(proba * 100, 1) #round to the nearest decimal
    })

    st.dataframe(prob_df)
    st.bar_chart(prob_df.set_index("Impact level"))



    #review current answers

    with st.expander("Review your submitted answers"):
        review_df = pd.DataFrame({
            "Question": df_input.columns,
            "Your Answer": df_input.iloc[0].values #get first row of vals, iloc = integer location
})

        st.dataframe(review_df, use_container_width=True, hide_index=True)
