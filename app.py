
import streamlit as st
import tensorflow as tf
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load model and tokenizer
model = tf.keras.models.load_model("disaster_tweet_model.keras")
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# Streamlit app UI
st.title("🌪️ Disaster Tweet Classifier")
st.write("Paste a tweet below to check if it's about a real disaster.")

tweet = st.text_area("Enter a tweet")

if st.button("Predict"):
    seq = tokenizer.texts_to_sequences([tweet])
    padded = pad_sequences(seq, maxlen=200, padding="pre")
    prob = model.predict(padded)[0][0]
    label = "🚨 Disaster Tweet" if prob > 0.5 else "✅ Not a Disaster Tweet"

    st.subheader(label)
    st.write(f"Confidence: {prob*100:.2f}%")
