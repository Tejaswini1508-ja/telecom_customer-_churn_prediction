import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Page configuration
st.set_page_config(
    page_title="Telecom Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# Load dataset and model
@st.cache_data
def load_data():
    return pd.read_csv("Cleaned_Telcom_Data.csv")

@st.cache_resource
def load_model():
    return joblib.load("decision_tree_model.pkl")

df = load_data()
model = load_model()

# Title
st.title("📊 Telecom Customer Churn Prediction")
st.write("Analyze customers and predict telecom customer churn.")

# Dataset overview
st.header("Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Customers", len(df))

col2.metric(
    "Churn Customers",
    (df["Churn"] == "Yes").sum()
)

churn_rate = (df["Churn"] == "Yes").mean() * 100

col3.metric("Churn Rate", f"{churn_rate:.2f}%")

# Dataset display
st.subheader("Customer Dataset")
st.dataframe(df.head(10), use_container_width=True)

# Churn visualization
st.subheader("Churn Distribution")

churn_counts = df["Churn"].value_counts()

fig, ax = plt.subplots()

ax.bar(churn_counts.index, churn_counts.values)

ax.set_xlabel("Churn")
ax.set_ylabel("Number of Customers")
ax.set_title("Customer Churn Distribution")

st.pyplot(fig)

# Prediction section
st.header("🔮 Predict Customer Churn")

st.write("Enter the customer details below.")

# Identify features
features = df.drop(columns=["Churn"])

# Use model's feature order when available
if hasattr(model, "feature_names_in_"):
    features = features[list(model.feature_names_in_)]

customer_data = {}

# Create input fields dynamically
for col in features.columns:

    unique_values = features[col].dropna().unique()

    if len(unique_values) <= 10:
        customer_data[col] = st.selectbox(
            col,
            unique_values.tolist()
        )

    elif pd.api.types.is_numeric_dtype(features[col]):

        min_value = float(features[col].min())
        max_value = float(features[col].max())

        customer_data[col] = st.slider(
            col,
            min_value=min_value,
            max_value=max_value,
            value=float(features[col].median())
        )

    else:
        customer_data[col] = st.selectbox(
            col,
            unique_values.tolist()
        )

# Prediction button
if st.button("Predict Churn"):

    new_customer = pd.DataFrame(
        [customer_data],
        columns=features.columns
    )

    prediction = model.predict(new_customer)[0]

    st.subheader("Prediction Result")

    if prediction == "Yes":
        st.error("⚠️ This customer is likely to churn.")

    else:
        st.success("✅ This customer is likely to stay.")

    # Probability
    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(new_customer)[0]

        classes = model.classes_

        if "Yes" in classes:
            churn_probability = probabilities[
                list(classes).index("Yes")
            ] * 100

            st.metric(
                "Churn Probability",
                f"{churn_probability:.2f}%"
            )

            st.progress(
                int(churn_probability)
            )

st.caption("Telecom Customer Churn Prediction Project")