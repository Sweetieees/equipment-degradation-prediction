import streamlit as st
import pandas as pd

st.title("Predictive Maintenance Dashboard")

st.write("This dashboard shows sensor behavior and model-based failure risk indicators.")

uploaded_file = st.file_uploader("Upload processed sensor data CSV", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.dataframe(df.head())

    engine_ids = df["unit_number"].unique()
    selected_engine = st.selectbox("Select engine", engine_ids)

    engine_data = df[df["unit_number"] == selected_engine]

    st.line_chart(engine_data.set_index("time_in_cycles")["sensor_11"])