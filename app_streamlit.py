

import numpy as np
import pandas as pd
import streamlit as st


import joblib

RANDOM_STATE = 42

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢", layout="centered")

st.title("🚢 Titanic Survival Predictor")
st.write("Enter passenger details to get a survival prediction.")

best_model=joblib.load("best_model.pkl")

        
# ---------- UI Inputs ----------


   
pclass = st.selectbox("Passenger Class (Pclass)", [1,2,3], index=2)
sex = st.selectbox("Sex", ["male","female"], index=0)
age = st.number_input("Age", min_value=0, max_value=100, value=30)
sibsp = st.number_input("Siblings/Spouses Aboard (SibSp)", min_value=0, max_value=10, value=0)
parch = st.number_input("Parents/Children Aboard (Parch)", min_value=0, max_value=10, value=0)
fare = st.number_input("Fare", min_value=0.0, max_value=10.0, step=0.1)
embarked = st.selectbox("Embarked", ["S","C","Q"], index=0)
    


input_df = pd.DataFrame([{
        "Pclass": pclass,
        "Sex": sex,
        "Age": age,
        "SibSp": sibsp,
        "Parch": parch,
        "Fare": fare,
        "Embarked": embarked
    }])



if st.button("predict The survival"):

   
     # Predict probability
    proba = best_model.predict_proba(input_df)[0][1]  # probability of class 1

    # Show result
    st.subheader("Survival Probability:")

    st.metric(
        label="Chance of Survival",
        value=f"{proba*100:.2f} %"
    )

    # Interpretation
    if proba >= 0.5:
        st.success("The passenger is more likely to SURVIVE.")
    else:
        st.error("The passenger is more likely NOT to survive.")


    st.progress(proba)
    



        
    prediction = best_model.predict(input_df)[0]
    st.success(f"Estimated suvival prediction: {prediction}")
    st.write("Developed by Himanshu Ranjan")