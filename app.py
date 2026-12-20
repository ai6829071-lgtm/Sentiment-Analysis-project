
import streamlit as st
import tensorflow as tf
import torch
import pickle
import json
import re
import emoji
import contractions
import nltk
import numpy as np

from pathlib import Path

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from tensorflow.keras.preprocessing.sequence import pad_sequences

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


# ==========================================
# 1. Streamlit Configuration
# ==========================================

st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="📊",
    layout="centered"
)


# ==========================================
# 2. NLTK Setup
# ==========================================

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

stop_words = set(stopwords.words('english'))

negation_words = {'not', 'no', 'nor', 'never'}

stop_words = stop_words - negation_words

lemmatizer = WordNetLemmatizer()


# ==========================================
# 3. Load Saved Models
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"


@st.cache_resource
def load_models():

    with open(MODEL_DIR / "keras_tokenizer.pkl", "rb") as file:
        keras_tokenizer = pickle.load(file)

    with open(MODEL_DIR / "label_encoder.pkl", "rb") as file:
        label_encoder = pickle.load(file)

    with open(MODEL_DIR / "sequence_config.json", "r") as file:
        sequence_config = json.load(file)

    max_len = sequence_config["max_len"]

    bilstm_model = tf.keras.models.load_model(
        MODEL_DIR / "bilstm_model.keras"
    )

    bert_path = MODEL_DIR / "distilbert_sentiment_model"

    bert_tokenizer = AutoTokenizer.from_pretrained(
        bert_path
    )

    bert_model = AutoModelForSequenceClassification.from_pretrained(
        bert_path
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    bert_model.to(device)

    bert_model.eval()

    return (
        keras_tokenizer,
        label_encoder,
        max_len,
        bilstm_model,
        bert_tokenizer,
        bert_model,
        device
    )


# ==========================================
# 4. Initialize Model Variables
# ==========================================

(
    keras_tokenizer,
    label_encoder,
    MAX_LEN,
    bilstm_model,
    bert_tokenizer,
    bert_model,
    device
) = load_models()


# ==========================================
# 5. Text Preprocessing
# ==========================================

def preprocess_text(text):

    text = text.lower()

    text = re.sub(r'http\S+|www\S+', '', text)

    text = re.sub(r'<.*?>', '', text)

    text = re.sub(r'@\w+', '', text)

    text = emoji.demojize(text)

    text = contractions.fix(text)

    text = re.sub(r'#', '', text)

    text = re.sub(r'[^a-zA-Z\s]', ' ', text)

    text = re.sub(r'\s+', ' ', text).strip()

    tokens = word_tokenize(text)

    tokens = [
        word for word in tokens
        if word not in stop_words
    ]

    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
    ]

    return ' '.join(tokens)


# ==========================================
# 6. BiLSTM Prediction
# ==========================================

def predict_bilstm(text):

    cleaned_text = preprocess_text(text)

    sequence = keras_tokenizer.texts_to_sequences(
        [cleaned_text]
    )

    padded_sequence = pad_sequences(
        sequence,
        maxlen=MAX_LEN,
        padding='post',
        truncating='post'
    )

    probabilities = bilstm_model.predict(
        padded_sequence,
        verbose=0
    )[0]

    predicted_class = np.argmax(probabilities)

    predicted_label = label_encoder.inverse_transform(
        [predicted_class]
    )[0]

    confidence = probabilities[predicted_class]

    return predicted_label, confidence, probabilities


# ==========================================
# 7. DistilBERT Prediction
# ==========================================

def predict_distilbert(text):

    inputs = bert_tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = bert_model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )[0].cpu().numpy()

    predicted_class = np.argmax(probabilities)

    predicted_label = label_encoder.inverse_transform(
        [predicted_class]
    )[0]

    confidence = probabilities[predicted_class]

    return predicted_label, confidence, probabilities


# ==========================================
# 8. Streamlit User Interface
# ==========================================

st.title("Sentiment Analysis Application")

st.write(
    "Enter a tweet to predict its sentiment using AI models."
)

st.divider()

user_text = st.text_area(
    "Enter your text:",
    placeholder="Write your tweet here..."
)

selected_model = st.selectbox(
    "Choose Model:",
    ["BiLSTM", "DistilBERT"]
)


if st.button("Predict"):

    if user_text.strip() == "":

        st.warning("Please enter some text.")

    else:

        with st.spinner("Predicting sentiment..."):

            if selected_model == "BiLSTM":

                prediction, confidence, probabilities = predict_bilstm(
                    user_text
                )

            else:

                prediction, confidence, probabilities = predict_distilbert(
                    user_text
                )

        st.success(
            f"Predicted Sentiment: {prediction}"
        )

        st.metric(
            "Confidence",
            f"{confidence * 100:.2f}%"
        )

        st.subheader("Class Probabilities")

        for label, probability in zip(
            label_encoder.classes_,
            probabilities
        ):

            st.write(
                f"{label}: {probability * 100:.2f}%"
            )

            st.progress(float(probability))


st.divider()

st.caption("NLP Sentiment Analysis Project | BiLSTM & DistilBERT")
