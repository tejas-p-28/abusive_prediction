import streamlit as st
import requests
import pandas as pd

API_URL = "http://localhost:8000/infer"

st.set_page_config(page_title="AI Safety Chat Demo", layout="wide")
st.title("AI Safety Chat Moderator")

# Sidebar for settings
st.sidebar.header("Settings")
session_id = st.sidebar.text_input("Session ID", value="demo_session")
user_id = st.sidebar.text_input("User ID", value="user_1")

# Initialize chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# --- Input form ---
with st.form("chat_form"):
    user_message = st.text_input("Enter a message:")
    submitted = st.form_submit_button("Send")

if submitted and user_message.strip():
    payload = {"session_id": session_id, "user_id": user_id, "text": user_message}
    try:
        response = requests.post(API_URL, json=payload, timeout=5)
        if response.status_code == 200:
            result = response.json()
            st.session_state.chat_history.append({
                "user": user_message,
                "label": result.get("label"),
                "score": result.get("score"),
                "action": result.get("action"),
                "explanation": result.get("explanation")
            })
        else:
            st.error(f"API error: {response.status_code} {response.text}")
    except requests.exceptions.RequestException as e:
        st.error(f"Error connecting to API: {e}")

# --- Display chat history safely ---
if st.session_state.chat_history:
    st.subheader("Chat History")

    # Debug: full chat history
    # st.write("DEBUG - Full Chat History:", st.session_state.chat_history)

    for idx, entry in enumerate(reversed(st.session_state.chat_history), 1):
        # st.write("DEBUG - Raw Entry:", entry)

        # Ensure it's a dictionary
        if not isinstance(entry, dict):
            st.write(f"Skipping invalid entry at index {idx}")
            continue

        # Extract safely
        user_text = entry.get('user', 'Unknown')
        label_display = entry.get('label', 'Unknown')
        action_display = entry.get('action', 'None')
        explanation = entry.get('explanation', '')

        score_value = entry.get('score', None)
        score_display = "N/A"

        # Convert score safely
        if score_value is not None:
            try:
                score_display = "{:.2f}".format(float(score_value))
            except (ValueError, TypeError):
                st.write("DEBUG - Score conversion failed:", score_value)

        # Display cleanly
        st.write(f"**User:** {user_text}")
        st.write(f"Prediction: {label_display} (Score: {score_display})")
        st.write(f"Action: {action_display}")
        if label_display == "abuse":
            st.markdown(f"<span style='color:red'>Prediction: {label_display} (Score: {score_display})</span>", unsafe_allow_html=True)
        else:
            st.markdown(f"<span style='color:green'>Prediction: {label_display} (Score: {score_display})</span>", unsafe_allow_html=True)

        if explanation:
            st.write(f"Explanation: {explanation}")
        st.markdown("---")
