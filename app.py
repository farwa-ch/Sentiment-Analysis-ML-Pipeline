import streamlit as st, sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.predict import predict

st.title("Sentiment Analysis (HKU++)")

text = st.text_area("Enter text")

if st.button("Predict"):
    pred,prob = predict(text)
    st.write(pred)
    st.write(prob)