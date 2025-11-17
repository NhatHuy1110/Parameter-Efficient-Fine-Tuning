import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

st.title("PEFT Sentiment Benchmark - Adapter vs LoRa vs Hadamard")

MODEL_PATHS = {
    "Adapter": "results/adapter",
    "LoRA": "results/lora",
    "Hadamard": "results/hadamard"
}

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")


def load_model(path):
    return AutoModelForSequenceClassification.from_pretrained(path).to("cpu")


text = st.text_input("Enter text", "I absolutely love this!")

if st.button("Predict"):
    for name, path in MODEL_PATHS.items():
        model = load_model(path)
        inputs = tokenizer(text, return_tensors="pt")

        with torch.no_grad():
            logits = model(**inputs).logits
            pred = torch.argmax(logits, dim=-1).item()

        label = "Positive" if pred == 1 else "Negative"
        st.write(f"### {name}: {label}")