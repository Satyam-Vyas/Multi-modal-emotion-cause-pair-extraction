import json
import os
import torch
import numpy as np
from transformers import BertTokenizer, BertModel

def extract_textual_features(text, tokenizer, model):
    inputs = tokenizer(text, return_tensors='pt', padding=True, truncation=True)
    with torch.no_grad():
        outputs = model(**inputs)
    cls_embedding = outputs.last_hidden_state[:, 0, :]  # [CLS] token embedding
    return cls_embedding.squeeze(0).numpy()  # Shape: (768,)

def save_features(features, filename, directory="features/"):
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, filename)
    np.save(path, features)
    print(f"Saved to {path}")

if __name__ == "__main__":
    # Load BERT model and tokenizer
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    model = BertModel.from_pretrained("bert-base-uncased")
    model.eval()

    # Read the JSON file
    with open("format.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    # Process each utterance
    for entry in data:
        utt_id = entry["utterance_id"]
        text = entry["text"]
        features = extract_textual_features(text, tokenizer, model)
        save_features(features, f"{utt_id}_bert.npy")