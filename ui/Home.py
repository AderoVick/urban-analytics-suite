import streamlit as st, requests
st.set_page_config(page_title="Urban Analytics Suite", layout="wide")
st.title("🏙️ Urban Analytics Suite")

api = st.text_input("API base", "http://127.0.0.1:8000")
if st.button("Ping API"):
    try:
        st.json(requests.get(f"{api}/health", timeout=5).json())
    except Exception as e:
        st.error(str(e))
st.caption("This project contains 300+ files (docs, data, tests) for demo purposes.")
