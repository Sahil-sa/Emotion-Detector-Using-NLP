import streamlit as st
import joblib

# Load saved files
model = joblib.load("emotion_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")
emotion_labels = joblib.load("emotion_labels.pkl")

# Reverse dictionary (number → emotion)
label_to_emotion = {v: k for k, v in emotion_labels.items()}

st.set_page_config(page_title="Emotion Detector", page_icon="😊")

st.title("🧠 Emotion Detection from Text")
st.write("Type a sentence and the model will predict the emotion!")

# User input
user_input = st.text_area("Enter your text here:")

if st.button("Predict Emotion"):
    if user_input.strip() == "":
        st.warning("Please enter some text first.")
    else:
        # Transform text using SAME TF-IDF vectorizer
        input_vec = vectorizer.transform([user_input])

        # Predict emotion
        prediction = model.predict(input_vec)[0]
        emotion = label_to_emotion[prediction]

        st.success(f"Predicted Emotion: **{emotion.upper()}**")
