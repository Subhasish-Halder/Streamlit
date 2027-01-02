
import os
import re
import json

import numpy as np
import streamlit as st
import tensorflow as tf

from tensorflow.keras.preprocessing.sequence import pad_sequences


# =====================================================
# CONFIGURATION
# =====================================================

MODEL_PATH = "sentiment_model.keras"
VOCAB_PATH = "tokenizer_word_index.json"
CONFIG_PATH = "config.json"


# =====================================================
# STREAMLIT PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Twitter Sentiment Analysis",
    page_icon="📊",
    layout="centered"
)

st.title("Twitter Sentiment Analysis")
st.write(
    "Enter a tweet or any text below to analyse its sentiment."
)


# =====================================================
# CHECK REQUIRED FILES
# =====================================================

required_files = [
    MODEL_PATH,
    VOCAB_PATH,
    CONFIG_PATH
]

missing_files = [
    file for file in required_files
    if not os.path.exists(file)
]

if missing_files:

    st.error(
        "Missing required model files: "
        + ", ".join(missing_files)
    )

    st.stop()


# =====================================================
# LOAD MODEL CONFIGURATION
# =====================================================

@st.cache_data
def load_config():

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


cfg = load_config()

NUM_WORDS = int(cfg.get("num_words", 5000))

MAX_LEN = int(cfg.get("max_length", 100))

LABELS = cfg.get(
    "labels",
    ["Negative", "Neutral", "Positive"]
)


# =====================================================
# LOAD VOCABULARY
# =====================================================

@st.cache_data
def load_vocabulary():

    with open(VOCAB_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


WORD_INDEX = load_vocabulary()


# =====================================================
# LOAD TRAINED MODEL
# =====================================================

@st.cache_resource
def load_trained_model():

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


try:

    model = load_trained_model()

except Exception as e:

    st.error(f"Unable to load trained model: {e}")

    st.stop()


# =====================================================
# VALIDATE MODEL CONFIGURATION
# =====================================================

model_classes = int(model.output_shape[-1])

if model_classes != len(LABELS):

    st.error(
        f"Model output classes ({model_classes}) "
        f"do not match configured labels ({len(LABELS)})."
    )

    st.stop()


if NUM_WORDS <= 1 or MAX_LEN <= 0:

    st.error("Invalid model configuration.")

    st.stop()


# =====================================================
# TEXT PREPROCESSING
# Must match training preprocessing
# =====================================================

def preprocess_text(text: str) -> str:

    if not isinstance(text, str):
        text = str(text)

    text = text.lower()

    # Remove URLs
    text = re.sub(
        r"https?://\S+|www\.\S+",
        "",
        text
    )

    # Remove mentions
    text = re.sub(
        r"@\w+",
        "",
        text
    )

    # Preserve hashtag words
    text = text.replace("#", "")

    # Remove special characters and numbers
    text = re.sub(
        r"[^a-z\s]",
        " ",
        text
    )

    # Remove extra whitespace
    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# =====================================================
# TEXT TO SEQUENCE
# =====================================================

def texts_to_sequences(texts, word_index):

    sequences = []

    for text in texts:

        tokens = text.split()

        sequence = []

        for token in tokens:

            index = word_index.get(token)

            if index is not None:

                index = int(index)

                if 0 < index < NUM_WORDS:

                    sequence.append(index)

            else:

                # OOV token is index 1 in training tokenizer
                sequence.append(1)

        sequences.append(sequence)

    return sequences


# =====================================================
# SENTIMENT PREDICTION
# =====================================================

def predict_sentiment(text: str):

    cleaned_text = preprocess_text(text)

    if not cleaned_text:

        raise ValueError(
            "No usable text remains after preprocessing."
        )

    sequences = texts_to_sequences(
        [cleaned_text],
        WORD_INDEX
    )

    if not sequences[0]:

        raise ValueError(
            "No known vocabulary words were found. "
            "Try entering a different sentence."
        )

    padded_sequence = pad_sequences(
        sequences,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post"
    )

    probabilities = model.predict(
        padded_sequence,
        verbose=0
    )[0]

    predicted_index = int(
        np.argmax(probabilities)
    )

    predicted_label = LABELS[predicted_index]

    confidence = float(
        probabilities[predicted_index]
    )

    return predicted_label, confidence, probabilities


# =====================================================
# STREAMLIT USER INTERFACE
# =====================================================

st.divider()

user_input = st.text_area(
    "Enter your text:",
    placeholder="Example: I am really happy with this product!",
    height=150
)

predict_button = st.button(
    "Analyse Sentiment",
    type="primary",
    use_container_width=True
)


# =====================================================
# DISPLAY PREDICTION
# =====================================================

if predict_button:

    text = user_input.strip()

    if not text:

        st.warning(
            "Please enter some text for analysis."
        )

    else:

        try:

            with st.spinner("Analysing sentiment..."):

                label, confidence, probabilities = (
                    predict_sentiment(text)
                )

            st.divider()

            st.subheader("Prediction Result")

            if label.lower() == "positive":

                st.success(
                    f"Sentiment: {label}"
                )

            elif label.lower() == "negative":

                st.error(
                    f"Sentiment: {label}"
                )

            else:

                st.info(
                    f"Sentiment: {label}"
                )

            st.metric(
                "Prediction Confidence",
                f"{confidence * 100:.2f}%"
            )

            st.subheader("Class Probabilities")

            for index, probability in enumerate(probabilities):

                percentage = float(probability) * 100

                st.write(
                    f"**{LABELS[index]}:** "
                    f"{percentage:.2f}%"
                )

                st.progress(
                    min(max(percentage / 100, 0.0), 1.0)
                )

        except Exception as e:

            st.error(
                f"Prediction failed: {str(e)}"
            )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "Powered by TensorFlow and LSTM Neural Networks"
)
