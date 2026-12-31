"""Predict the sentiment of one typed Hinglish text with the fine-tuned HingRoBERTa (LoRA r=16).

Run from the project root:
    python src/predict.py "yaar ye movie bahut acchi thi!!"

The demo in app/main.py uses the same SentimentClassifier.
"""

import os
import re
import sys

import torch
import yaml
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from preprocess import clean_text
from train_transformer import ID2LABEL, LABEL2ID, LABELS

PROJECT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CONFIG_PATH = os.path.join(PROJECT_ROOT, "configs", "demo.yaml")


# ---------------------------------------------------------------------------------------------
# Typed text -> the format of the dataset
# ---------------------------------------------------------------------------------------------
# clean_text() was written for the dataset, where every tweet is already split into tokens:
#   dataset:  "awesome !! # Hit https // t . co / AbC123"      typed:  "awesome!! #Hit https://t.co/AbC123"
# On typed text it would leave "awesome!!", "#hit" and the whole link as they are, which the model never
# saw in training. So typed text is first split the way the dataset is, and then goes through clean_text().

TYPED_URL_PATTERN = re.compile(r"https?://\S+")
TYPED_HASHTAG_PATTERN = re.compile(r"#(?=\w)")                   # a "#" directly in front of a word
# One letter of any language. Hindi vowel signs do not count as letters in Python, so the Devanagari
# block is added. Digits are left out on purpose: the dataset keeps "2019)" and "3.5" together.
LETTER = r"(?:[^\W\d_]|[\u0900-\u097F])"
PUNCTUATION = r'[.!?;()"…]+'                                     # a run such as "!!" or "..." stays one token
PUNCTUATION_AFTER_LETTER = re.compile(rf"(?<={LETTER})({PUNCTUATION})")
PUNCTUATION_BEFORE_LETTER = re.compile(rf"({PUNCTUATION})(?={LETTER})")


def split_like_dataset(text):
    """Put typed text into the dataset's token format. Text that already has this format is not changed."""
    text = TYPED_URL_PATTERN.sub("http", text)                   # clean_text() turns links into "http" too
    text = TYPED_HASHTAG_PATTERN.sub("# ", text)                 # clean_text() then removes the lone "#"
    text = text.replace(",", " ").replace(":", " ")              # the dataset contains no "," and no ":" at all
    text = PUNCTUATION_AFTER_LETTER.sub(r" \1", text)            # "hai!!" -> "hai !!"
    text = PUNCTUATION_BEFORE_LETTER.sub(r"\1 ", text)           # "...sach" -> "... sach"
    return text


# ---------------------------------------------------------------------------------------------
# The classifier
# ---------------------------------------------------------------------------------------------

class SentimentClassifier:
    """A trained model + its tokenizer. predict() takes one text and returns a dictionary."""

    def __init__(self, model, tokenizer, max_length):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()                # eval() switches dropout off
        self.tokenizer = tokenizer
        self.max_length = max_length

    def predict(self, text):
        cleaned = clean_text(split_like_dataset(text))
        if cleaned == "":
            raise ValueError("There is no text left after cleaning. Please write a few words.")

        # Tokenize without a limit first, only to know whether the text will be cut
        n_tokens = len(self.tokenizer(cleaned)["input_ids"])
        inputs = self.tokenizer(cleaned, truncation=True, max_length=self.max_length, return_tensors="pt")
        inputs = {"input_ids": inputs["input_ids"].to(self.device),
                  "attention_mask": inputs["attention_mask"].to(self.device)}
        with torch.no_grad():                                    # no learning, just predicting
            logits = self.model(**inputs).logits[0]              # 3 scores for this one text
        probs = torch.softmax(logits, dim=0).tolist()            # scores -> probabilities that sum to 1

        best = probs.index(max(probs))
        return {
            "label": LABELS[best],
            "confidence": probs[best],
            "probabilities": dict(zip(LABELS, probs)),
            "cleaned_text": cleaned,                             # what the model really saw
            "truncated": n_tokens > self.max_length,
        }


def load_config():
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_classifier():
    """The pretrained HingRoBERTa + our saved LoRA adapter and classification head."""
    config = load_config()
    adapter_dir = os.path.join(PROJECT_ROOT, config["adapter_dir"])
    if not os.path.isdir(adapter_dir):
        sys.exit(f"{config['adapter_dir']} not found. Train it first (needs an NVIDIA GPU, about 10 minutes):\n"
                 f"  python src/train_transformer.py --model {config['base_model']} --lora --r 16 --lr 2e-4 --seed 44")
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
    base = AutoModelForSequenceClassification.from_pretrained(
        config["base_model"], num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID)
    model = PeftModel.from_pretrained(base, adapter_dir)
    return SentimentClassifier(model, tokenizer, config["max_length"])


def main():
    sys.stdout.reconfigure(encoding="utf-8")                     # print Hindi / emoji safely on Windows
    if len(sys.argv) != 2:
        sys.exit('usage: python src/predict.py "your text"')
    result = load_classifier().predict(sys.argv[1])
    print("model saw:", result["cleaned_text"])
    print(f"sentiment: {result['label']} ({result['confidence']:.2f})")
    for label, probability in result["probabilities"].items():
        print(f"  {label:8s} {probability:.3f}")


if __name__ == "__main__":
    main()
