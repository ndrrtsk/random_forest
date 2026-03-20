from randomforestregr import RandomForest
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import time
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pickle
import io
import time

st.title("My implementation of random forest")

st.sidebar.header("Settings", text_alignment="center")
with st.sidebar.form(key='data'):

    dataset_name = st.sidebar.selectbox(options =('BMW', 'California Houses', 'Student Performance'), label="Select dataset",key="data")
    n_estimators = st.sidebar.slider("Number of trees",20, 100,50, key="trs")
    max_depth = st.sidebar.slider("Depth of trees",3, 30,15, key="dpt")
    submit_button = st.form_submit_button(label='Train Model',icon_position="left", help='pip')

# print(dataset_name)

@st.cache_data
def load_data(dataset_name):
    if dataset_name=="BMW":
        df = pd.read_csv('bmw_global_sales_2018_2025.csv')
        df.head()
        df.info()

        print(df.columns)
        target = 'Units_Sold'
        X = df.drop(columns=[target])
        y = df[target]
        X = pd.get_dummies(X)

        X = X.to_numpy(dtype=np.float64)
        y = y.to_numpy(dtype=np.float64)
    elif dataset_name=="Student Performance":
        df = pd.read_csv("Student_Performance.csv")
        df.head()
        df.info()
        df['Extracurricular Activities'] = df['Extracurricular Activities'].map({'Yes': 1, 'No': 0})
        target = "Performance Index"
        features = [col for col in df.columns if col!= target]
        X = df[features].to_numpy(dtype=np.float64)
        y = df[target].to_numpy(dtype=np.float64)
        # print(df.columns)
    elif dataset_name=="California Houses":
        df = pd.read_csv("housing.csv")
        print(df.head())
        print(df.info())

        # цільова змінна
        target = 'median_house_value'
        
        df = pd.get_dummies(df, columns=['ocean_proximity'], dtype=int)
        
        df = df.dropna()
        
        X = df.drop(columns=[target]).to_numpy(dtype=np.float64)
        y = df[target].to_numpy(dtype=np.float64)
    return X,y
 
if submit_button:
    X,y = load_data(dataset_name)

    X_train, X_test, y_train, y_test = train_test_split(

        X, y, test_size=0.2, random_state=42
    )
    start_time = time.time()
    with st.spinner('Training the forest... 🌲🌲🌲'):
        model = RandomForest(
            n_estimators=n_estimators,
            max_depth=max_depth,
            max_features='sqrt',
            random_state=42)
        model.fit(X_train,y_train)
        y_pred = model.predict(X_test)
    training_duration = time.time() - start_time
    with st.spinner('Training the sklearn forest... '):
        sk_model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            max_features='sqrt',
            random_state=42
        )
        sk_model.fit(X_train, y_train)
        sk_y_pred = sk_model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    buffer = io.BytesIO()
    pickle.dump(model, buffer)
    buffer.seek(0)
    st.divider()
    col1, col2, col3,col4 = st.columns(4)
    col1.metric("RMSE", f"{rmse:.2f}")
    col2.metric("MSE", f"{mse:.2f}")
    col3.metric("R² Score", f"{r2:.4f}")
    col4.metric("Time duration", f"{training_duration:.2f} seconds")
    # Optional: simple plot
    st.subheader("Prediction vs Actual")
    st.line_chart(pd.DataFrame({'Actual': y_test[:50], "Predicted": y_pred[:50], "sklearn prediction":sk_y_pred[:50]}))
    st.divider()
    st.subheader("💾 Saving results")
    st.download_button(
        label="Завантажити навчену модель (.pkl)",
        data=buffer,
        file_name=f"rf_model_{dataset_name}_{n_estimators}trees.pkl",
        mime="application/octet-stream",
        help="Here you can download trained Random Forest model on selected dataset"
    )






