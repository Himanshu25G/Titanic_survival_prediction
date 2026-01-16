🚢 Titanic Survival Prediction — Machine Learning Project

This project predicts the probability of survival for Titanic passengers based on 6 input features.
It uses ColumnTransformer, Pipeline, SMOTE, GridSearchCV, and a Streamlit web app for real-time prediction.

📊 Features Used (6 Columns)

The model uses the following six features:

Age

Fare

Sex

Pclass

SibSp

Parch

These features are preprocessed and fed into the machine learning model using a clean automated Pipeline.

🧠 Machine Learning Workflow
1. Data Preprocessing

Handled using ColumnTransformer:

Numerical Features

Age

Fare

SibSp

Parch

Steps applied:

Missing value imputation (mean)

Scaling using StandardScaler

Categorical Features

Sex

Pclass

Steps applied:

Missing value imputation (most frequent)

OneHotEncoding

2. ML Pipeline

The entire workflow is automated using:

preprocessing → SMOTE → model


This ensures:

No data leakage

Clean reproducible pipeline

Easy deployment

3. Hyperparameter Tuning

Used GridSearchCV to test multiple models:

Logistic Regression

Random Forest

SVM

KNN

Best model was automatically selected based on performance.

4. Model Evaluation Metrics

Metrics calculated:

Accuracy

Precision

Recall

F1 Score

Confusion Matrix

💾 Saving the Trained Pipeline

The final trained model is saved as:

titanic_pipeline.pkl

🌐 Streamlit App (Survival Probability Predictor)

A Streamlit app is included to predict survival probability in real-time using the trained pipeline.
