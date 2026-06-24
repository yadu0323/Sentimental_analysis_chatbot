import streamlit as st
from transformers import pipeline

@st.cache_resource
def load_model():
    return pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

classifier = load_model()

st.title("🤖 NLP Sentiment Analysis Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

user_input = st.chat_input("Type your message...")

if user_input:

    st.session_state.messages.append({"role": "user", "content": user_input})

    result = classifier(user_input)

    sentiment = result[0]["label"]
    confidence = result[0]["score"]

    if sentiment == "POSITIVE":
        bot_reply = f"😊 Positive Sentiment\n\nConfidence: {confidence:.2%}"
    else:
        bot_reply = f"😔 Negative Sentiment\n\nConfidence: {confidence:.2%}"

    st.session_state.messages.append({"role": "assistant", "content": bot_reply})

    st.rerun()