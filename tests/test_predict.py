"""Tests for src/predict.py: turning typed text into the dataset's format, and the classifier output.

Uses a tiny randomly initialised RoBERTa and a tiny tokenizer, so no model has to be downloaded.
"""

import os
import sys

import pytest
from transformers import BertTokenizerFast, RobertaConfig, RobertaForSequenceClassification

# Make `src/` importable when running pytest from the project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from predict import SentimentClassifier, load_config, split_like_dataset  # noqa: E402
from preprocess import clean_text  # noqa: E402

VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "nahi", "bahut", "accha", "hai", "film", "ok"]


@pytest.fixture
def classifier(tmp_path):
    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text("\n".join(VOCAB), encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(vocab_file))
    config = RobertaConfig(vocab_size=len(VOCAB), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                           intermediate_size=32, num_labels=3, pad_token_id=0, max_position_embeddings=40)
    return SentimentClassifier(RobertaForSequenceClassification(config), tokenizer, max_length=16)


# ---------------------------------------------------------------- split_like_dataset
def cleaned(text):
    """What the model sees for a typed text."""
    return clean_text(split_like_dataset(text))


def test_typed_url_becomes_http():
    assert cleaned("dekho https://t.co/AbC123xyz abhi") == "dekho http abhi"
    assert cleaned("http://youtu.be/watch?v=abc") == "http"


def test_typed_hashtag_loses_its_hash():
    assert cleaned("#HappyBirthday bhai") == "happybirthday bhai"


def test_typed_mention_becomes_user():
    assert cleaned("@rahul_k thanks") == "@user thanks"


def test_punctuation_is_separated_from_words():
    assert cleaned("awesome!!") == "awesome !!"
    assert cleaned("kya baat hai...sach?") == "kya baat hai ... sach ?"
    assert cleaned("बहुत अच्छी!") == "बहुत अच्छी !"


def test_commas_and_colons_are_dropped_because_the_dataset_has_none():
    assert cleaned("bakwas film, paisa: waste") == "bakwas film paisa waste"
    assert cleaned("film,paisa") == "film paisa"


def test_numbers_and_contractions_stay_whole():
    assert cleaned("rating 3.5 don't") == "rating 3.5 don't"


def test_text_already_in_dataset_format_is_unchanged():
    raw = "RT @ Nehr _ who # Hit bahut accha hai !! https // t . co / AbC123xyz \U0001F614\U0001F614"
    assert split_like_dataset(raw) == raw


# ---------------------------------------------------------------- SentimentClassifier
def test_predict_returns_label_probabilities_and_cleaned_text(classifier):
    result = classifier.predict("Bahut accha hai!!")
    assert list(result["probabilities"]) == ["negative", "neutral", "positive"]
    assert sum(result["probabilities"].values()) == pytest.approx(1.0)
    assert result["label"] == max(result["probabilities"], key=result["probabilities"].get)
    assert result["confidence"] == result["probabilities"][result["label"]]
    assert result["cleaned_text"] == "bahut accha hai !!"


def test_predict_is_repeatable_because_dropout_is_off(classifier):
    assert classifier.predict("nahi ok") == classifier.predict("nahi ok")


def test_long_text_is_cut_and_reported(classifier):
    assert classifier.predict("bahut " * 100)["truncated"] is True
    assert classifier.predict("bahut accha")["truncated"] is False


def test_text_with_nothing_left_after_cleaning_is_rejected(classifier):
    for text in ["", "   ", "#", ", :"]:
        with pytest.raises(ValueError):
            classifier.predict(text)


def test_config_has_the_settings_the_demo_needs():
    config = load_config()
    assert config["base_model"] == "l3cube-pune/hing-roberta"
    assert "lora_r16" in config["adapter_dir"] and config["max_length"] == 64
