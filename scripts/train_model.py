import pandas as pd
import torch
from datasets import Dataset
import evaluate
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model
import numpy as np
from sklearn.model_selection import train_test_split
import re 


# dataset
file_path = 'data/youtube_chat_jogja_clean.csv'

def advanced_clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'\b\w*\d+\w*\b', '', text)
    return text

try:
    df = pd.read_csv(file_path)
    if 'cleaned_message' not in df.columns or 'label' not in df.columns:
        raise ValueError("File CSV harus memiliki kolom 'cleaned_message' dan 'label'.")
    df = df.dropna(subset=['cleaned_message', 'label'])
    df.rename(columns={'cleaned_message': 'text', 'label': 'labels'}, inplace=True)
    df['labels'] = df['labels'].astype(int)

except FileNotFoundError:
    print(f"File tidak ditemukan")
    exit()
except Exception as e:
    print(f"Terjadi kesalahan saat memuat data: {e}")
    exit()

X_train, X_val, y_train, y_val = train_test_split(
    df['text'], df['labels'], test_size=0.2, random_state=42, stratify=df['labels']
)

train_dataset = Dataset.from_dict({'text': X_train.tolist(), 'labels': y_train.tolist()})
val_dataset = Dataset.from_dict({'text': X_val.tolist(), 'labels': y_val.tolist()})

# model
model_checkpoint = 'indobenchmark/indobert-base-p1'
tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)
model = AutoModelForSequenceClassification.from_pretrained(model_checkpoint, num_labels=2)
id2label = {0: "non-judol", 1: "judol"}

# Lora config
peft_config = LoraConfig(
    task_type="SEQ_CLS",
    r=4,
    lora_alpha=32,
    lora_dropout=0.01,
    target_modules = ['query', 'key', 'value']
)
model = get_peft_model(model, peft_config)

def tokenize_function(examples):
    return tokenizer(examples['text'], padding="max_length", truncation=True)

tokenized_train_dataset = train_dataset.map(tokenize_function, batched=True)
tokenized_val_dataset = val_dataset.map(tokenize_function, batched=True)

# evaluate
def compute_metrics(eval_pred):
    metric = evaluate.load("accuracy")
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return metric.compute(predictions=predictions, references=labels)

# training argument
training_args = TrainingArguments(
    output_dir="./models/finetuned_model_lora",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=3,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
)

# create trainer object
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train_dataset,
    eval_dataset=tokenized_val_dataset,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics
)   
trainer.train()

# simpan model setelah fine-tuninh
trainer.save_model("./models/finetuned_model_lora")
tokenizer.save_pretrained("./models/finetuned_model_lora")
print("\nAnalisis")

predicted_labels = []

# looping data sebanyak pesan
for text in df['text']:
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        logits = model(**inputs).logits
    predictions = torch.argmax(logits, dim=1)
    predicted_labels.append(predictions.tolist()[0])

df['predicted_label_id'] = predicted_labels
df['predicted_label_str'] = df['predicted_label_id'].map(id2label)

output_csv_path = 'output/hasil_analisis_lengkap.csv'
df.to_csv(output_csv_path, index=False)
print(f"\nAnalisis selesai! Path hasil: '{output_csv_path}'")