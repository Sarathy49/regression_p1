import streamlit as st
import pickle
import numpy as np
import pandas as pd

# =========================
# Load Saved Models
# =========================
model = pickle.load(open("restaurant_price_model.pkl", "rb"))
kmeans = pickle.load(open("geo_cluster_model.pkl", "rb"))
city_price_mean = pickle.load(open("city_price_encoding.pkl", "rb"))

# Global fallback mean
global_mean = city_price_mean.mean()

# =========================
# Streamlit UI
# =========================
st.title("🍽 Restaurant Pricing Prediction System")
st.write("Predict the average cost for two customers")

# User Inputs
country_code = st.number_input("Country Code", min_value=1, value=1)

city = st.text_input("City Name")

latitude = st.number_input("Latitude", value=28.61)
longitude = st.number_input("Longitude", value=77.20)

price_range = st.slider("Price Range (1-4)", 1, 4, 2)

table_booking = st.selectbox("Has Table Booking?", ["No", "Yes"])
online_delivery = st.selectbox("Has Online Delivery?", ["No", "Yes"])
delivering_now = st.selectbox("Is Delivering Now?", ["No", "Yes"])

cuisine_count = st.number_input("Number of Cuisines Offered", min_value=1, value=2)

# Convert binary inputs
table_booking = 1 if table_booking == "Yes" else 0
online_delivery = 1 if online_delivery == "Yes" else 0
delivering_now = 1 if delivering_now == "Yes" else 0

# =========================
# Prediction Logic
# =========================
if st.button("Predict Price"):

    # ---- Geo Cluster (Fix KMeans warning) ----
    geo_input = pd.DataFrame([[latitude, longitude]],
                             columns=['Latitude', 'Longitude'])
    geo_cluster = kmeans.predict(geo_input)[0]

    # ---- Safe City Encoding ----
    if city in city_price_mean.index:
        city_price_level = city_price_mean[city]
    else:
        city_price_level = global_mean

    # ---- Build Input Dictionary (Exact Training Order) ----
    input_dict = {
        'Country Code': country_code,
        'Longitude': longitude,
        'Latitude': latitude,
        'Has Table booking': table_booking,
        'Has Online delivery': online_delivery,
        'Is delivering now': delivering_now,
        'Price range': price_range,
        'Cuisine_Count': cuisine_count,
        'Geo_Cluster': geo_cluster,
        'City_Price_Level': city_price_level
    }

    input_data = pd.DataFrame([input_dict])

    # Ensure exact column order used during training
    input_data = input_data[
        ['Country Code',
         'Longitude',
         'Latitude',
         'Has Table booking',
         'Has Online delivery',
         'Is delivering now',
         'Price range',
         'Cuisine_Count',
         'Geo_Cluster',
         'City_Price_Level']
    ]

    # ---- Predict ----
    prediction_log = model.predict(input_data)[0]
    prediction_price = np.expm1(prediction_log)

    st.success(f"💰 Estimated Average Cost for Two: ${round(prediction_price, 2)}")