import streamlit as st
import pickle
import pandas as pd

st.set_page_config(layout="wide")
with open("encoding_model.pkl","rb") as e:
  encoder=pickle.load(e)
with open("model.pkl","rb") as m:
  model=pickle.load(m)

st.title("Flight Price Prediction")

st.markdown("### Enter Flight Details")

with st.form("flight_form"):
    
             
    col1, col2, col3, col4 = st.columns(4)

    
    with col1:
        airline      = st.selectbox("Airline",
                                   ["SpiceJet","AirAsia","Vistara","GO_FIRST","Indigo","Air_India"])
        st.write("")
        st.write("")
        st.write("")
        
        departure_time   = st.selectbox("Departure Time",
                                       ["Early_Morning","Morning","Afternoon","Evening","Night","Late_Night"],index=1)

    with col2:
        source_city = st.selectbox("Source City",
                                       ["Delhi","Hyderabad","Bangalore","Mumbai","Chennai","Kolkata"])
        st.write("")
        st.write("")
        st.write("")
        flight_class = st.selectbox("Class",
                                   ["Economy","Business"])

    with col3:
        destination_city = st.selectbox("Destination City",
                                       ["Delhi","Hyderabad","Bangalore","Mumbai","Chennai","Kolkata"],index=2)
        st.write("")
        st.write("")
        st.write("")
        stops        = st.selectbox("Stops",
                                   ["two_or_more","one","zero"])

    with col4:
        arrival_time = st.selectbox("Arrival Time",
                                   ["Early_Morning","Morning","Afternoon","Evening","Night","Late_Night"])
        st.write("")
        st.write("")
        st.write("")
        days_left    = st.slider("Days Left", 1, 49, 15, key="days_left_slider")
    st.write("")
    st.write("")
    st.write("")
    submitted = st.form_submit_button("Predict Price", use_container_width=True)

if submitted:
    input_data = pd.DataFrame([{
        'airline': airline,
        'source_city': source_city,
        'destination_city': destination_city,
        'departure_time': departure_time,
        'arrival_time': arrival_time,
        'stops': stops,
        'class': flight_class,
        'days_left': days_left
    }])

    try:
        X_input = encoder.transform(input_data)
        predicted_price = model.predict(X_input)[0]
        st.write(f"### Predicted Price: ₹{predicted_price:,.2f}")
    except Exception as e:
        st.error(f"Prediction error: {e}")