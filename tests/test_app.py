"""Tests for app/main.py (API + Gradio page), using a fake classifier so no model is needed."""

import os
import sys

import pytest
from fastapi.testclient import TestClient

# Make `app/` importable when running pytest from the project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

from main import MAX_CHARACTERS, create_app  # noqa: E402


class FakeClassifier:
    """Always answers "positive", and rejects "#" the way the real one rejects text that cleans to nothing."""

    def predict(self, text):
        if text.strip() in ("", "#"):
            raise ValueError("no text left after cleaning")
        return {"label": "positive", "confidence": 0.8,
                "probabilities": {"negative": 0.1, "neutral": 0.1, "positive": 0.8},
                "cleaned_text": text.lower(), "truncated": False}


@pytest.fixture
def client():
    return TestClient(create_app(FakeClassifier()))


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200 and response.json() == {"status": "ok"}


def test_predict_returns_the_classifier_result(client):
    response = client.post("/predict", json={"text": "Bahut accha"})
    assert response.status_code == 200
    body = response.json()
    assert body["label"] == "positive" and body["confidence"] == 0.8
    assert body["cleaned_text"] == "bahut accha"
    assert set(body["probabilities"]) == {"negative", "neutral", "positive"}


def test_bad_input_gives_422_not_a_crash(client):
    for body in [{}, {"text": ""}, {"text": "   "}, {"text": "#"}, {"text": "a" * (MAX_CHARACTERS + 1)}]:
        assert client.post("/predict", json=body).status_code == 422, body


def test_gradio_page_is_served_at_the_root_and_does_not_hide_the_api(client):
    assert client.get("/").status_code == 200
    assert "gradio" in client.get("/").text.lower()
    assert client.get("/docs").status_code == 200
