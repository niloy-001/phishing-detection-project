import os
import pickle
import re
import warnings
from flask import Flask, render_template, request
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

warnings.filterwarnings("ignore", category=UserWarning)

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_pickle(filename):
    path = os.path.join(BASE_DIR, filename)
    with open(path, "rb") as f:
        return pickle.load(f)


# 1. Classical ML artifacts
vectorizer = load_pickle("vectorizer.pki")
lr_model = load_pickle("pishing.pki")      # Logistic Regression
nb_model = load_pickle("pishing.mnb")      # Multinomial Naive Bayes

# 2. 1D-CNN artifacts (safe loader for file, SavedModel dir, or fallback)
cnn_tokenizer = load_pickle("keras_tokenizer.pickle")
CNN_MAXLEN = 200
CNN_PATH = os.path.join(BASE_DIR, "phishing_1d_cnn_model.keras")

cnn_model = None
cnn_mode = None  # "keras", "tfsm", or None
cnn_load_error = None


def load_cnn_artifact(path: str):
    global cnn_model, cnn_mode, cnn_load_error
    if not os.path.exists(path):
        cnn_load_error = "phishing_1d_cnn_model.keras not found."
        return

    if os.path.isfile(path):
        try:
            cnn_model = tf.keras.models.load_model(path)
            cnn_mode = "keras"
            return
        except Exception as e:
            cnn_load_error = f"Keras file load failed: {e}"
            return

    if os.path.isdir(path):
        has_saved_model = os.path.exists(os.path.join(path, "saved_model.pb"))
        if has_saved_model:
            try:
                cnn_model = tf.keras.layers.TFSMLayer(path, call_endpoint="serving_default")
                cnn_mode = "tfsm"
                return
            except Exception as e:
                cnn_load_error = f"SavedModel TFSMLayer load failed: {e}"
                return

        contents = os.listdir(path)
        cnn_load_error = (
            "phishing_1d_cnn_model.keras is a directory, not a .keras archive "
            f"(contents: {contents[:8]}). Re-download the .keras file from Colab."
        )


load_cnn_artifact(CNN_PATH)

# 3. DistilBERT artifacts
DISTILBERT_CANDIDATES = [
    os.path.join(BASE_DIR, "distilbert_checkpoints", "checkpoint-1250"),
    os.path.join(BASE_DIR, "distilbert_checkpoints"),
]
DISTILBERT_MAXLEN = 128

distilbert_tokenizer = None
distilbert_model = None
distilbert_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
distilbert_load_error = None


def resolve_distilbert_dir() -> str | None:
    for candidate in DISTILBERT_CANDIDATES:
        if os.path.isdir(candidate) and os.path.exists(os.path.join(candidate, "config.json")):
            return candidate
    return None


def load_distilbert_artifact():
    global distilbert_tokenizer, distilbert_model, distilbert_load_error

    model_dir = resolve_distilbert_dir()
    if model_dir is None:
        distilbert_load_error = (
            "DistilBERT checkpoint with config.json not found under distilbert_checkpoints."
        )
        return

    try:
        distilbert_tokenizer = AutoTokenizer.from_pretrained(model_dir)
        distilbert_model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        distilbert_model.to(distilbert_device)
        distilbert_model.eval()
    except Exception as e:
        distilbert_tokenizer = None
        distilbert_model = None
        distilbert_load_error = f"DistilBERT load failed: {e}"


load_distilbert_artifact()


def clean_url(url: str) -> str:
    return re.sub(r"^https?://(www\.)?", "", url.strip())


def format_label(raw_pred) -> str:
    val = str(raw_pred).strip().lower()
    if val in ("bad", "1", "phishing", "label_1"):
        return "This is a Phishing website !!"
    if val in ("good", "0", "benign", "safe", "label_0"):
        return "This is healthy and good website !!"
    return f"Prediction: {raw_pred}"


def predict_cnn(cleaned_url: str) -> str:
    if cnn_model is None or cnn_mode is None:
        return f"CNN unavailable: {cnn_load_error}"

    seq = cnn_tokenizer.texts_to_sequences([cleaned_url])
    padded = pad_sequences(seq, maxlen=CNN_MAXLEN, padding="post", truncating="post")
    padded_f32 = tf.cast(padded, tf.float32)

    if cnn_mode == "keras":
        prob = float(cnn_model.predict(padded, verbose=0)[0][0])
    else:
        outputs = cnn_model(padded_f32)
        if isinstance(outputs, dict):
            first_tensor = next(iter(outputs.values()))
        else:
            first_tensor = outputs
        prob = float(tf.reshape(first_tensor, [-1])[0].numpy())

    return (
        "This is a Phishing website !!"
        if prob >= 0.5
        else "This is healthy and good website !!"
    )


def predict_distilbert(cleaned_url: str) -> str:
    if distilbert_model is None or distilbert_tokenizer is None:
        return f"DistilBERT unavailable: {distilbert_load_error}"

    encoded = distilbert_tokenizer(
        cleaned_url,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=DISTILBERT_MAXLEN,
    )
    encoded = {k: v.to(distilbert_device) for k, v in encoded.items()}

    with torch.no_grad():
        outputs = distilbert_model(**encoded)
        probs = torch.softmax(outputs.logits, dim=-1)[0]
        pred_id = int(torch.argmax(probs).item())
        confidence = float(probs[pred_id].item())

    id2label = getattr(distilbert_model.config, "id2label", {}) or {}
    raw_label = id2label.get(pred_id, id2label.get(str(pred_id), pred_id))
    formatted = format_label(raw_label)

    # Label mapping fallback if config uses generic LABEL_0 / LABEL_1
    if formatted.startswith("Prediction:"):
        formatted = (
            "This is a Phishing website !!"
            if pred_id == 1
            else "This is healthy and good website !!"
        )

    return f"{formatted} (confidence: {confidence:.2%})"


def predict_with_model(model_name: str, cleaned_url: str) -> str:
    if model_name == "logistic":
        features = vectorizer.transform([cleaned_url])
        return format_label(lr_model.predict(features)[0])

    if model_name == "naive_bayes":
        features = vectorizer.transform([cleaned_url])
        return format_label(nb_model.predict(features)[0])

    if model_name == "cnn":
        return predict_cnn(cleaned_url)

    if model_name == "distilbert":
        return predict_distilbert(cleaned_url)

    return "Invalid model selected !!"


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    selected_model = "logistic"
    url_value = ""

    if request.method == "POST":
        url_value = request.form.get("url", "")
        selected_model = request.form.get("model", "logistic")
        cleaned = clean_url(url_value)

        try:
            prediction = predict_with_model(selected_model, cleaned)
        except Exception as e:
            prediction = f"Error: {e}"

    return render_template(
        "index.html",
        predict=prediction,
        selected_model=selected_model,
        url=url_value,
        cnn_ready=(cnn_model is not None),
        distilbert_ready=(distilbert_model is not None),
    )


if __name__ == "__main__":
    app.run(debug=True, port=5001)