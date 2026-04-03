from randomforestregr import RandomForest
from tree_viz_tab import show_tree_tab
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import time
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import pickle
import io

st.title("My implementation of random forest")

# ====================== SIDEBAR ======================
st.sidebar.header("Settings")
with st.sidebar.form(key='data'):
    dataset_name = st.sidebar.selectbox(
        "Select dataset",
        options=('BMW', 'California Houses', 'Student Performance'),
        key="data"
    )
    n_estimators = st.sidebar.slider("Number of trees", 20, 100, 50, key="trs")
    max_depth = st.sidebar.slider("Depth of trees", 3, 30, 15, key="dpt")
    submit_button = st.form_submit_button(label='Train Model')

# ====================== LOAD DATA ======================
@st.cache_data
def load_data(dataset_name):
    if dataset_name == "BMW":
        df = pd.read_csv('bmw_global_sales_2018_2025.csv')
        target = 'Units_Sold'
        df_train, df_test = train_test_split(df, test_size=0.2, random_state=42)
        
        X_train_pd = pd.get_dummies(df_train.drop(columns=[target]), dtype=np.float64)
        X_test_pd  = pd.get_dummies(df_test.drop(columns=[target]),  dtype=np.float64)
        
        all_cols = sorted(set(X_train_pd.columns) | set(X_test_pd.columns))
        X_train_pd = X_train_pd.reindex(columns=all_cols, fill_value=0)
        X_test_pd  = X_test_pd.reindex(columns=all_cols, fill_value=0)
        feature_names = list(all_cols)

        return (X_train_pd.to_numpy(dtype=np.float64),
                X_test_pd.to_numpy(dtype=np.float64),
                df_train[target].to_numpy(dtype=np.float64),
                df_test[target].to_numpy(dtype=np.float64),
                df_test.reset_index(drop=True), target, feature_names)

    elif dataset_name == "Student Performance":
        df = pd.read_csv("Student_Performance.csv")
        df['Extracurricular Activities'] = df['Extracurricular Activities'].map({'Yes': 1, 'No': 0})
        target = "Performance Index"
        df_train, df_test = train_test_split(df, test_size=0.2, random_state=42)
        feature_names = list(df_train.drop(columns=[target]).columns)
        
        X_train = df_train.drop(columns=[target]).to_numpy(dtype=np.float64)
        X_test  = df_test.drop(columns=[target]).to_numpy(dtype=np.float64)
        y_train = df_train[target].to_numpy(dtype=np.float64)
        y_test  = df_test[target].to_numpy(dtype=np.float64)
        
        return X_train, X_test, y_train, y_test, df_test.reset_index(drop=True), target, feature_names

    elif dataset_name == "California Houses":
        df = pd.read_csv("housing.csv").dropna()
        target = 'median_house_value'
        df_train, df_test = train_test_split(df, test_size=0.2, random_state=42)
        
        X_train_pd = pd.get_dummies(df_train.drop(columns=[target]), columns=['ocean_proximity'], dtype=np.float64)
        X_test_pd  = pd.get_dummies(df_test.drop(columns=[target]),  columns=['ocean_proximity'], dtype=np.float64)
        
        all_cols = sorted(set(X_train_pd.columns) | set(X_test_pd.columns))
        X_train_pd = X_train_pd.reindex(columns=all_cols, fill_value=0)
        X_test_pd  = X_test_pd.reindex(columns=all_cols, fill_value=0)
        feature_names = list(all_cols)

        return (X_train_pd.to_numpy(dtype=np.float64),
                X_test_pd.to_numpy(dtype=np.float64),
                df_train[target].to_numpy(dtype=np.float64),
                df_test[target].to_numpy(dtype=np.float64),
                df_test.reset_index(drop=True), target, feature_names)

# ====================== ТРЕНУВАННЯ ======================
if submit_button:
    with st.spinner('Training the forest... 🌲🌲🌲'):
        X_train, X_test, y_train, y_test, df_test, target_name, feature_names = load_data(dataset_name)
        start_time = time.time()
        model = RandomForest(
            n_estimators=n_estimators,
            max_depth=max_depth,
            max_features='sqrt',
            random_state=42)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        sk_model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            max_features='sqrt',
            random_state=42)
        sk_model.fit(X_train, y_train)
        sk_y_pred = sk_model.predict(X_test)

        training_duration = time.time() - start_time
        st.session_state.training_duration = training_duration

        # Зберігаємо все в session_state
        st.session_state.model = model
        st.session_state.y_pred = y_pred
        st.session_state.sk_y_pred = sk_y_pred
        st.session_state.y_test = y_test
        st.session_state.df_test = df_test
        st.session_state.target_name = target_name
        st.session_state.feature_names = feature_names
        st.session_state.training_duration = training_duration
        st.session_state.dataset_name = dataset_name
        st.session_state.n_estimators = n_estimators

        st.success(f"The model on {dataset_name} has been successfully trained!")

if 'model' in st.session_state:
    st.divider()

    tab_metrics, tab_tree = st.tabs(["📊 Metrics and Charts", "🌲 How a tree divides"])

    with tab_tree:
        show_tree_tab()

    with tab_metrics:
        analysis_type = st.selectbox(
            "What exactly do you want to analyze?",
            options=[
                "Complete metrics across the entire test suite",
                "Metrics only within the specified range + filters"
            ],
            key="analysis_type"
        )

        y_test = st.session_state.y_test
        y_pred = st.session_state.y_pred
        sk_y_pred = st.session_state.sk_y_pred
        df_test = st.session_state.df_test
        target_name = st.session_state.target_name

        if analysis_type == "Complete metrics across the entire test suite":
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_test, y_pred)
            
            col1, col2, col3 = st.columns(3)
            col1.metric("RMSE", f"{rmse:.2f}")
            col2.metric("R² Score", f"{r2:.4f}")
            col3.metric("Time", f"{st.session_state.training_duration:.2f} s.")

            st.subheader("Prediction vs. Reality (the first 50 examples)")
            st.line_chart(pd.DataFrame({
                'Actual': y_test[:50],
                "Predicted (RF)": y_pred[:50],
                "sklearn prediction": sk_y_pred[:50]
            }))

        else: 
            st.subheader("🔎 Filters")
            
            target_min, target_max = float(y_test.min()), float(y_test.max())
            min_val, max_val = st.slider(
                f"Range {target_name}",
                min_value=target_min,
                max_value=target_max,
                value=(target_min, target_max),
                step=max(0.01, (target_max - target_min) / 200)
            )
            
            mask = (y_test >= min_val) & (y_test <= max_val)

            cat_columns = [
                col for col in df_test.columns 
                if col != target_name 
                and (df_test[col].dtype == 'object' or df_test[col].nunique() <= 20)
            ]
            
            cat_mask = np.full(len(df_test), True)
            
            if cat_columns:
                st.write("**Filter by category:**")
                for col in cat_columns:
                    unique_vals = sorted(df_test[col].dropna().unique().astype(str))
                    selected = st.multiselect(
                        f"{col}",
                        options=unique_vals,
                        default=unique_vals,
                        key=f"cat_filter_{col}"
                    )
                    if selected:
                        col_mask = df_test[col].astype(str).isin(selected).to_numpy()
                        cat_mask = cat_mask & col_mask
            
            final_mask = mask & cat_mask
            y_test_sub = y_test[final_mask]
            y_pred_sub = y_pred[final_mask]
            sk_y_pred_sub = sk_y_pred[final_mask]
            
            if len(y_test_sub) == 0:
                st.warning("There are no examples in this filter ")
            else:
                st.success(f"Number of examples in the filter: **{len(y_test_sub)}**")
                
                mse_sub = mean_squared_error(y_test_sub, y_pred_sub)
                rmse_sub = np.sqrt(mse_sub)
                r2_sub = r2_score(y_test_sub, y_pred_sub)
                
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("RMSE", f"{rmse_sub:.2f}")
                col2.metric("MSE", f"{mse_sub:.2f}")
                col3.metric("R²", f"{r2_sub:.4f}")
                col4.metric("Percentage of used data", f"{len(y_test_sub)/len(y_test):.1%}")
                
                st.subheader("Prediction vs. Reality in the selected filter")
                st.line_chart(pd.DataFrame({
                    'Actual': y_test_sub[:50],
                    "Predicted": y_pred_sub[:50],
                    "sklearn prediction": sk_y_pred_sub[:50]
                }))


if 'model' in st.session_state:
    st.divider()
    st.subheader("💾 Save results")
    buffer = io.BytesIO()
    pickle.dump(st.session_state.model, buffer)
    buffer.seek(0)
    st.download_button(
        label="Download the trained model (.pkl)",
        data=buffer,
        file_name=f"rf_model_{st.session_state.dataset_name}_{st.session_state.n_estimators}trees.pkl",
        mime="application/octet-stream"
    )
else:
    st.info("👈 Click **Train Model** in the sidebar to get started!")