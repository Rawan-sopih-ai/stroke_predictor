#!/usr/bin/env python
# coding: utf-8

# # importing libraries

# In[2]:


import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


# In[ ]:


st.set_page_config(page_title="Stroke Prediction ML App", layout="wide")


st.title("🧠 Stroke Prediction using Machine Learning")
st.write("This app predicts the probability of **stroke** based on patient data.")


# # Load Data

# In[ ]:


@st.cache_data
def load_data():
    df = pd.read_csv("healthcare-dataset-stroke-data.csv")
    return df


df = load_data()


# # Data Cleaning

# In[ ]:


df = df.drop(columns=['id'])


# Handle missing values (NaN, N/A, unknown, etc.)
# Replace common missing indicators with NaN
missing_values = ['N/A', 'NA', 'n/a', 'na', 'unknown', 'Unknown']
df = df.replace(missing_values, np.nan)


# Fill missing BMI with median
if df['bmi'].isnull().sum() > 0:
    df['bmi'] = df['bmi'].fillna(df['bmi'].median())


# duplicatxe
dup_count = df.duplicated().sum()
st.write("Duplicate rows:", dup_count)

df = df.drop_duplicates()

#outliers
def handle_outliers_iqr(df, col):
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    return df[(df[col] >= lower) & (df[col] <= upper)]

for col in ['bmi', 'avg_glucose_level']:
    df = handle_outliers_iqr(df, col)


# # Features & Target

# In[ ]:


X = df.drop(columns=['stroke'])
y = df['stroke']

st.subheader("⚖️ Class Distribution")
st.write("Class distribution:")
st.write(y.value_counts(normalize=True))



categorical_features = X.select_dtypes(include=['object']).columns
numerical_features = X.select_dtypes(exclude=['object']).columns


# # Preprocessing

# In[ ]:


preprocessor = ColumnTransformer(
transformers=[
('num', StandardScaler(), numerical_features),
('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
]
)


# # Model Selection

# In[ ]:


model_name = st.sidebar.selectbox(
"Choose ML Model",
("Logistic Regression", "Random Forest")
)


if model_name == "Logistic Regression":
    model = LogisticRegression(
        max_iter=1000,
        class_weight='balanced'
    )
else:
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight='balanced'
    )

pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', model)
])


# # Train Model

# In[ ]:


X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.2, random_state=42, stratify=y
)


pipeline.fit(X_train, y_train)


y_pred = pipeline.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)


# # Model Performance

# In[ ]:


st.subheader("📊 Model Performance")
st.write(f"**Accuracy:** {accuracy:.2f}")

with st.expander("Classification Report"):
    st.text(classification_report(y_test, y_pred))


# # User Input

# In[ ]:


st.subheader("🧪 Predict Stroke for New Patient")

col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Age", 0, 120, 45)
    hypertension = st.selectbox("Hypertension", [0, 1])
    heart_disease = st.selectbox("Heart Disease", [0, 1])
    avg_glucose_level = st.number_input("Avg Glucose Level", 50.0, 300.0, 100.0)

with col2:
    bmi = st.number_input("BMI", 10.0, 60.0, 25.0)
    gender = st.selectbox("Gender", df['gender'].unique())
    ever_married = st.selectbox("Ever Married", df['ever_married'].unique())

with col3:
    work_type = st.selectbox("Work Type", df['work_type'].unique())
    Residence_type = st.selectbox("Residence Type", df['Residence_type'].unique())
    smoking_status = st.selectbox("Smoking Status", df['smoking_status'].unique())


# # Prediction

# In[ ]:


input_df = pd.DataFrame({
    'gender': [gender],
    'age': [age],
    'hypertension': [hypertension],
    'heart_disease': [heart_disease],
    'ever_married': [ever_married],
    'work_type': [work_type],
    'Residence_type': [Residence_type],
    'avg_glucose_level': [avg_glucose_level],
    'bmi': [bmi],
    'smoking_status': [smoking_status]
})

if st.button("🔍 Predict"):
    prediction = pipeline.predict(input_df)[0]
    prob = pipeline.predict_proba(input_df)[0][1]

    if prediction == 1:
        st.error(f"⚠️ High Risk of Stroke (Probability: {prob:.2f})")
    else:
        st.success(f"✅ Low Risk of Stroke (Probability: {prob:.2f})")

st.markdown("---")
st.caption("Machine Learning Project | Streamlit App")


# In[ ]:





# In[ ]:




