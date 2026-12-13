import streamlit as st
import pandas as pd
import plotly.express as px

# Page configuration
st.set_page_config(page_title="Airline Passenger Satisfaction", layout="wide")

# 1. Project Title & Description
st.title("✈️ Airline Passenger Satisfaction Analysis & Prediction")
st.markdown("""
This interactive dashboard presents insights from **129,880 airline passenger records** processed using **Apache Spark (PySpark)**. 
Explore key satisfaction drivers, filter passenger segments, and review our Machine Learning evaluation results.
""")

# Load Spark-processed dataset
@st.cache_data
def load_data():
    import os
    return pd.read_csv(os.path.join(os.path.dirname(__file__), "cleaned_flights.csv"))

df = load_data()

# 2. Sidebar Interactive Filters
st.sidebar.header("Filter Passengers")
selected_class = st.sidebar.multiselect("Flight Class", options=df["Class"].unique(), default=df["Class"].unique())
selected_travel = st.sidebar.multiselect("Type of Travel", options=df["Type of Travel"].unique(), default=df["Type of Travel"].unique())
selected_customer = st.sidebar.multiselect("Customer Type", options=df["Customer Type"].unique(), default=df["Customer Type"].unique())

# Apply filters
filtered_df = df[
    (df["Class"].isin(selected_class)) &
    (df["Type of Travel"].isin(selected_travel)) &
    (df["Customer Type"].isin(selected_customer))
]

# 3. Key Performance Indicators (KPIs)
st.subheader("📊 Key Performance Indicators (KPIs)")
col1, col2, col3, col4 = st.columns(4)

total_passengers = len(filtered_df)
sat_rate = (filtered_df["satisfaction"] == "satisfied").mean() * 100 if total_passengers > 0 else 0
avg_delay = filtered_df["Departure Delay in Minutes"].mean() if total_passengers > 0 else 0
avg_distance = filtered_df["Flight Distance"].mean() if total_passengers > 0 else 0

col1.metric("Total Passengers", f"{total_passengers:,}")
col2.metric("Satisfaction Rate", f"{sat_rate:.1f}%")
col3.metric("Avg Departure Delay", f"{avg_delay:.1f} mins")
col4.metric("Avg Flight Distance", f"{avg_distance:,.0f} km")

st.divider()

# 4. Interactive Visualizations
st.subheader("📈 Exploratory Data Insights")
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    fig_class = px.histogram(
        filtered_df, x="Class", color="satisfaction", barmode="group",
        title="Satisfaction Distribution by Flight Class",
        color_discrete_sequence=["#EF553B", "#00CC96"]
    )
    st.plotly_chart(fig_class, use_container_width=True)

with chart_col2:
    fig_travel = px.histogram(
        filtered_df, x="Type of Travel", color="satisfaction", barmode="group",
        title="Satisfaction by Type of Travel",
        color_discrete_sequence=["#EF553B", "#00CC96"]
    )
    st.plotly_chart(fig_travel, use_container_width=True)

# Service ratings comparison chart
service_cols = [
    "Inflight wifi service", "Ease of Online booking", "Food and drink",
    "Online boarding", "Seat comfort", "Inflight entertainment",
    "On-board service", "Leg room service", "Baggage handling",
    "Checkin service", "Inflight service", "Cleanliness"
]
avg_services = filtered_df.groupby("satisfaction")[service_cols].mean().reset_index()
avg_melted = avg_services.melt(id_vars="satisfaction", var_name="Service", value_name="Average Rating")

fig_services = px.bar(
    avg_melted, x="Average Rating", y="Service", color="satisfaction",
    barmode="group", orientation="h",
    title="Average Service Ratings (0–5): Satisfied vs. Dissatisfied",
    color_discrete_sequence=["#EF553B", "#00CC96"]
)
st.plotly_chart(fig_services, use_container_width=True)

st.divider()

# 5. Machine Learning Model Results (PySpark MLlib)
st.subheader("🤖 PySpark Machine Learning Model Evaluation")
st.markdown("Three classification models were trained on 80% of the data and evaluated on 20% unseen test data using PySpark MLlib:")

ml_results = pd.DataFrame({
    "Model": ["Logistic Regression", "Random Forest Classifier", "Gradient Boosted Trees (Best)"],
    "Accuracy (%)": [87.62, 92.46, 94.36],
    "F1-Score (%)": [87.59, 92.44, 94.35],
    "AUC-ROC (%)": [92.80, 97.28, 98.65]
})

res_col1, res_col2 = st.columns([1, 1.5])
with res_col1:
    st.dataframe(ml_results, use_container_width=True, hide_index=True)

with res_col2:
    fig_ml = px.bar(
        ml_results, x="Model", y="Accuracy (%)", text="Accuracy (%)",
        title="Model Accuracy Comparison (%)", color="Model",
        color_discrete_sequence=["#636EFA", "#FFA15A", "#00CC96"]
    )
    fig_ml.update_traces(textposition="outside")
    fig_ml.update_yaxes(range=[80, 100])
    st.plotly_chart(fig_ml, use_container_width=True)
