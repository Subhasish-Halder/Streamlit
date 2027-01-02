
import os
import re
import json
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


# =====================================================
# CONFIGURATION
# =====================================================

CSV_FILE = "Twitter_Data.csv"

NUM_WORDS = 5000
MAX_LEN = 100
EPOCHS = 5
BATCH_SIZE = 32

RANDOM_STATE = 42

MODEL_FILE = "sentiment_model.keras"
TOKENIZER_FILE = "tokenizer_word_index.json"
CONFIG_FILE = "config.json"

LABELS = ["Negative", "Neutral", "Positive"]


# =====================================================
# REPRODUCIBILITY
# =====================================================

np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)


# =====================================================
# COLUMN DETECTION
# =====================================================

TEXT_CANDIDATES = [
    "text", "tweet", "content", "review", "message"
]

LABEL_CANDIDATES = [
    "sentiment", "category", "label", "target", "polarity"
]


def pick_column(df, candidates, kind):

    columns = {str(c).strip().lower(): c for c in df.columns}

    for candidate in candidates:
        if candidate in columns:
            return columns[candidate]

    if kind == "text":

        object_cols = df.select_dtypes(
            include=["object", "string"]
        ).columns.tolist()

        if object_cols:
            return object_cols[0]

    raise ValueError(
        f"Could not identify {kind} column. "
        f"Available columns: {df.columns.tolist()}"
    )


# =====================================================
# TEXT CLEANING
# =====================================================

def clean_text(text):

    if pd.isna(text):
        return ""

    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", "", text)

    # Remove mentions
    text = re.sub(r"@\w+", "", text)

    # Remove hashtag symbol but preserve words
    text = text.replace("#", "")

    # Remove special characters and numbers
    text = re.sub(r"[^a-z\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


# =====================================================
# LABEL MAPPING
# =====================================================

def map_labels(series):

    s = series.astype("string").str.strip().str.lower()

    # Identify missing labels
    valid_mask = s.notna() & (s != "")

    s = s[valid_mask]

    if s.empty:
        raise ValueError(
            "No valid sentiment labels found. "
            "Inspect the sentiment column in your CSV."
        )

    print("\nOriginal sentiment distribution:")
    print(s.value_counts(dropna=False))

    # Standard text labels
    string_mapping = {
        "negative": 0,
        "neutral": 1,
        "positive": 2
    }

    unique_values = set(s.unique())

    if unique_values.issubset(set(string_mapping)):

        y = s.map(string_mapping)

        # Handle binary datasets
        if 1 not in y.values:
            LABELS_USED = ["Negative", "Positive"]
            y = y.map({0: 0, 2: 1})

        else:
            LABELS_USED = LABELS

    else:

        # Numeric labels
        numeric = pd.to_numeric(s, errors="coerce")

        if numeric.isna().any():
            raise ValueError(
                "Unknown sentiment values: "
                f"{s[numeric.isna()].unique().tolist()}"
            )

        unique_values = sorted(numeric.unique().tolist())

        if unique_values == [-1, 0, 1]:

            y = numeric.map({
                -1: 0,
                0: 1,
                1: 2
            })

            LABELS_USED = LABELS

        elif unique_values == [0, 1, 2]:

            y = numeric

            LABELS_USED = LABELS

        elif unique_values == [0, 2, 4]:

            y = numeric.map({
                0: 0,
                2: 1,
                4: 2
            })

            LABELS_USED = LABELS

        elif unique_values == [0, 1]:

            y = numeric

            LABELS_USED = ["Negative", "Positive"]

        else:

            raise ValueError(
                f"Unsupported sentiment labels: {unique_values}"
            )

    y = y.astype(int)

    return y, LABELS_USED


# =====================================================
# LOAD DATASET
# =====================================================

print("\nLoading Twitter dataset...")

if not os.path.exists(CSV_FILE):
    raise FileNotFoundError(
        f"Dataset not found: {CSV_FILE}"
    )

data = pd.read_csv(CSV_FILE)

print("\nDataset shape:", data.shape)
print("CSV columns:", data.columns.tolist())

text_col = pick_column(
    data,
    TEXT_CANDIDATES,
    "text"
)

label_col = pick_column(
    data,
    LABEL_CANDIDATES,
    "label"
)

print("\nUsing text column:", text_col)
print("Using label column:", label_col)


# =====================================================
# PREPROCESS DATA
# =====================================================

data = data[[text_col, label_col]].copy()

data["clean_text"] = data[text_col].apply(clean_text)

# Remove rows with empty text
data = data[data["clean_text"].str.len() > 0].copy()

# Map sentiment labels
data["label"], LABELS_USED = map_labels(
    data[label_col]
)

# Drop any invalid rows
data = data.dropna(subset=["clean_text", "label"])

data["label"] = data["label"].astype(int)

X = data["clean_text"]
y = data["label"]

print("\nProcessed dataset shape:", data.shape)

print("\nFinal sentiment distribution:")

for index, label in enumerate(LABELS_USED):
    print(
        f"{label}:",
        int((y == index).sum())
    )

if len(data) < 10:
    raise ValueError(
        "Insufficient valid samples for model training."
    )

if y.nunique() < 2:
    raise ValueError(
        "At least two sentiment classes are required."
    )


# =====================================================
# TRAIN TEST SPLIT
# =====================================================

class_counts = y.value_counts()

can_stratify = (
    class_counts.min() >= 2
    and len(class_counts) >= 2
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y if can_stratify else None
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# =====================================================
# TOKENIZATION
# =====================================================

tokenizer = Tokenizer(
    num_words=NUM_WORDS,
    oov_token="<OOV>"
)

tokenizer.fit_on_texts(X_train)

X_train_seq = tokenizer.texts_to_sequences(X_train)
X_test_seq = tokenizer.texts_to_sequences(X_test)

X_train_pad = pad_sequences(
    X_train_seq,
    maxlen=MAX_LEN,
    padding="post",
    truncating="post"
)

X_test_pad = pad_sequences(
    X_test_seq,
    maxlen=MAX_LEN,
    padding="post",
    truncating="post"
)

num_classes = len(LABELS_USED)

y_train_oh = tf.keras.utils.to_categorical(
    y_train,
    num_classes=num_classes
)

y_test_oh = tf.keras.utils.to_categorical(
    y_test,
    num_classes=num_classes
)


# =====================================================
# BUILD LSTM MODEL
# =====================================================

model = Sequential([

    tf.keras.Input(shape=(MAX_LEN,)),

    Embedding(
        input_dim=NUM_WORDS,
        output_dim=100
    ),

    LSTM(128),

    Dense(64, activation="relu"),

    Dropout(0.5),

    Dense(
        num_classes,
        activation="softmax"
    )

])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nModel architecture:")

model.summary()


# =====================================================
# TRAIN MODEL
# =====================================================

print("\nStarting model training...\n")

history = model.fit(
    X_train_pad,
    y_train_oh,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_test_pad, y_test_oh),
    verbose=1
)


# =====================================================
# MODEL EVALUATION
# =====================================================

print("\nEvaluating model...")

loss, accuracy = model.evaluate(
    X_test_pad,
    y_test_oh,
    verbose=0
)

print(f"\nTest Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy:.4f}")

predictions = model.predict(
    X_test_pad,
    verbose=0
)

y_pred = np.argmax(predictions, axis=1)

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        y_pred,
        labels=list(range(num_classes)),
        target_names=LABELS_USED,
        zero_division=0
    )
)

print("\nConfusion Matrix:\n")

print(
    confusion_matrix(
        y_test,
        y_pred,
        labels=list(range(num_classes))
    )
)


# =====================================================
# SAVE MODEL AND ARTIFACTS
# =====================================================

print("\nSaving model...")

model.save(MODEL_FILE)

with open(TOKENIZER_FILE, "w", encoding="utf-8") as f:

    json.dump(
        tokenizer.word_index,
        f,
        ensure_ascii=False,
        indent=2
    )

config = {
    "num_words": NUM_WORDS,
    "max_length": MAX_LEN,
    "labels": LABELS_USED,
    "num_classes": num_classes,
    "tensorflow_version": tf.__version__
}

with open(CONFIG_FILE, "w", encoding="utf-8") as f:

    json.dump(
        config,
        f,
        indent=2
    )


# =====================================================
# COMPLETION
# =====================================================

print("\n" + "=" * 50)

print("TRAINING COMPLETED SUCCESSFULLY!")

print("=" * 50)

print("\nSaved files:")

print("1.", MODEL_FILE)
print("2.", TOKENIZER_FILE)
print("3.", CONFIG_FILE)

print("\nFinal Test Accuracy:", round(accuracy * 100, 2), "%")
