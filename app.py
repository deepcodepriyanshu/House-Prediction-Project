import streamlit as st
import pandas as pd
import joblib
import os

# Page configuration
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("models/house_price_model.pkl")

model = load_model()

# Get locations learned by the trained model
locations = list(
    model.named_steps["preprocessor"]
    .named_transformers_["location"]
    .categories_[0]
)

# Application title
st.title("🏠 House Price Prediction System")

st.write(
    "Predict house prices using Machine Learning "
    "based on property details."
)

st.divider()

# Sidebar
st.sidebar.header("🏡 Enter House Details")

location = st.sidebar.selectbox(
    "Select Location",
    locations
)

area = st.sidebar.number_input(
    "Area (Square Feet)",
    min_value=300,
    max_value=10000,
    value=1200
)

bedrooms = st.sidebar.selectbox(
    "Number of Bedrooms (BHK)",
    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
)

bathrooms = st.sidebar.selectbox(
    "Number of Bathrooms",
    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
)

# Main section
st.subheader("Property Information")

col1, col2, col3 = st.columns(3)

col1.metric("Selected Area", f"{area} sq.ft")
col2.metric("Bedrooms", bedrooms)
col3.metric("Bathrooms", bathrooms)

st.write("Selected Location:", location)

st.divider()

# Prediction
if st.button("🔍 Predict House Price", type="primary"):

    input_data = pd.DataFrame({
        "location": [location],
        "Area": [area],
        "bath": [bathrooms],
        "BHK": [bedrooms]
    })

    prediction = model.predict(input_data)[0]

    st.success("House Price Prediction Completed!")

    st.metric(
        label="Estimated House Price",
        value=f"₹ {max(0, prediction):.2f} Lakhs"
    )

    st.info(
        "This is an estimated price based on the "
        "historical training dataset. Actual property "
        "prices may vary."
    )

# Dataset section
st.divider()

st.subheader("📊 Dataset Overview")

if os.path.exists("dataset/Bengaluru_House_Data.csv"):

    data = pd.read_csv(
        "dataset/Bengaluru_House_Data.csv"
    )

    col1, col2 = st.columns(2)

    col1.metric("Total Records", len(data))
    col2.metric("Total Features", len(data.columns))

    st.subheader("Dataset Preview")

    st.dataframe(
        data.head(20),
        use_container_width=True
    )

# Footer
st.divider()

st.write(
    "Developed using Python, Pandas, "
    "Scikit-learn and Streamlit."
)

st.caption(
    "House Price Prediction Project | Machine Learning"
)