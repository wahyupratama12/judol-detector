from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel, PeftConfig
import re

# --- [BAGIAN 1: FLASK SETUP] ---
app = Flask(__name__)
CORS(app)

# --- [BAGIAN 2: MEMUAT MODEL AI] ---
print("Memuat model AI, mohon tunggu...")
model_path = "./models/finetuned_model_lora"

config = PeftConfig.from_pretrained(model_path)
model_base = AutoModelForSequenceClassification.from_pretrained(
    config.base_model_name_or_path, num_labels=2
)
model = PeftModel.from_pretrained(model_base, model_path)
tokenizer = AutoTokenizer.from_pretrained(model_path)

id2label = {0: "non-judol", 1: "judol"}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
print(f"Model berhasil dimuat dan berjalan di: {device}")

# --- [BAGIAN 3: FUNGSI BANTUAN] ---
def clean_text(text):
    text = text.lower()
    char_map = {'3': 'e', '4': 'a', '5': 's', '0': 'o', '1': 'i', '!': ' ', '@': ' '}
    for char, replacement in char_map.items():
        text = text.replace(char, replacement)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def predict_comment(comment):
    inputs = tokenizer(comment, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
    predictions = torch.argmax(logits, dim=1)
    predicted_label = id2label[predictions.tolist()[0]]
    return predicted_label

# --- [BAGIAN 4: ENDPOINT API] ---
@app.route("/predict", methods=["GET"])
def home():
    return "Server jalan bro! Gunakan endpoint /predict untuk POST teks."

@app.route("/predict", methods=["get"])
def predict():
    data = request.get_json()
    if not data or "text" not in data:
        return jsonify({"error": "Teks tidak ditemukan"}), 400
    
    input_text = data["text"]
    cleaned_text = clean_text(input_text)
    
    if cleaned_text:
        hasil_prediksi = predict_comment(cleaned_text)
    else:
        hasil_prediksi = "non-judol"
    
    return jsonify({
        "prediction": hasil_prediksi,
        "original_text": input_text
    })

# --- [BAGIAN 5: RUN SERVER] ---
if __name__ == "__main__":
    app.run(port=5000, debug=False)
