import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load the saved pipeline
model = joblib.load("house_price_model.joblib")

st.set_page_config(page_title="Suggested Listing Price", page_icon="🏠", layout="centered")
st.title("Suggested Listing Price")
st.write("Enter property details below to get an instant valuation.")

col1, col2 = st.columns(2)

with col1:
    overall_qual = st.slider("Overall Quality (1–10)", 1, 10, 6)
    overall_cond = st.slider("Overall Condition (1–10)", 1, 10, 5)
    gr_liv_area = st.number_input("Above Ground Living Area (sq ft)", min_value=300, max_value=5000, value=1500, step=50)
    lot_area = st.number_input("Lot Area (sq ft)", min_value=1000, max_value=50000, value=8500, step=250)
    year_built = st.number_input("Year Built", min_value=1872, max_value=2010, value=1990)
    year_remod = st.number_input("Year Remodeled / Added", min_value=1950, max_value=2010, value=2000)

with col2:
    total_bsmt_sf = st.number_input("Total Basement Area (sq ft)", min_value=0, max_value=4000, value=1000, step=50)
    bsmt_fin_sf1 = st.number_input("Finished Basement Area (sq ft)", min_value=0, max_value=3000, value=400, step=50)
    garage_cars = st.selectbox("Garage Capacity (cars)", [0, 1, 2, 3, 4], index=2)
    garage_type = st.selectbox(
        "Garage Type",
        ["Attchd", "Detchd", "BuiltIn", "Basment", "CarPort", "2Types", "None"]
    )
    central_air = st.selectbox("Central Air Conditioning", ["Y", "N"])
    neighborhood = st.selectbox(
        "Neighborhood",
        [
            "NAmes", "CollgCr", "OldTown", "Edwards", "Somerst", "Gilbert",
            "NridgHt", "Sawyer", "NWAmes", "SawyerW", "BrkSide", "Crawfor",
            "Mitchel", "NoRidge", "Timber", "IDOTRR", "ClearCr", "StoneBr",
            "SWISU", "MeadowV", "Blmngtn", "BrDale", "Veenker", "NPkVill", "Blueste"
        ]
    )

if st.button("Get Suggested Price", type="primary"):
    input_df = pd.DataFrame([{
        "OverallQual": overall_qual,
        "GrLivArea": gr_liv_area,
        "TotalBsmtSF": total_bsmt_sf,
        "GarageCars": garage_cars,
        "YearBuilt": year_built,
        "LotArea": lot_area,
        "GarageType": garage_type,
        "YearRemodAdd": year_remod,
        "OverallCond": overall_cond,
        "CentralAir": central_air,
        "Neighborhood": neighborhood,
        "BsmtFinSF1": bsmt_fin_sf1
    }])

    # Predict (log scale) and convert back to dollars
    log_pred = model.predict(input_df)[0]
    price = np.expm1(log_pred)

    st.success(f"### Suggested Listing Price: **${price:,.0f}**")
