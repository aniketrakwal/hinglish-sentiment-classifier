"""The demo: a JSON API (FastAPI) and a web page (Gradio) in one server.

Run from the project root:
    python app/main.py
Then open http://127.0.0.1:8000 (web page) or http://127.0.0.1:8000/docs (API documentation).
"""

import argparse
import os
import sys

import gradio as gr
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Make `src/` importable, so the demo uses the same code as the experiments
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from predict import load_classifier  # noqa: E402

MAX_CHARACTERS = 1000          # a tweet has at most 280; this only stops someone from sending a whole book

# Written for this demo, not taken from the dataset
EXAMPLES = [
    "yaar ye movie bahut acchi thi, maza aa gaya!! 😍",
    "bilkul bakwas service hai, paisa waste ho gaya 😡",
    "kal ka match kitne baje start hoga?",
    "Congratulations bhai, so proud of you! 🎉",
]


class PredictRequest(BaseModel):
    """The JSON body of POST /predict. FastAPI answers 422 by itself if it does not fit."""
    text: str = Field(min_length=1, max_length=MAX_CHARACTERS)


class PredictResponse(BaseModel):
    label: str
    confidence: float
    probabilities: dict[str, float]
    cleaned_text: str          # what the model saw after preprocessing
    truncated: bool            # True if the text was longer than the model's limit of 64 tokens


def create_page(classifier):
    """The Gradio web page."""

    def analyse(text):
        try:
            result = classifier.predict(text)
        except ValueError as error:
            raise gr.Error(str(error))                 # shown as a message on the page
        if result["truncated"]:
            gr.Warning("The text is long: only the first 64 tokens were used.")
        return result["probabilities"], result["cleaned_text"]

    with gr.Blocks(title="Hinglish Sentiment", analytics_enabled=False) as page:
        gr.Markdown("# Hinglish Sentiment\nWrite a Hindi-English mixed sentence and see whether the model reads it "
                    "as positive, neutral or negative.")
        with gr.Row():
            with gr.Column():
                text = gr.Textbox(label="Your text", lines=3, max_length=MAX_CHARACTERS,
                                  placeholder="yaar ye movie bahut acchi thi!!")
                button = gr.Button("Analyse", variant="primary")
                gr.Examples(EXAMPLES, inputs=text)
            with gr.Column():
                probabilities = gr.Label(label="Sentiment")
                cleaned = gr.Textbox(label="What the model saw after cleaning", interactive=False)
        gr.Markdown("The model is right on about 3 of 4 tweets of the test set. Neutral is its weakest class, and a "
                    "high percentage does not guarantee a correct answer.")
        button.click(analyse, inputs=text, outputs=[probabilities, cleaned])
        text.submit(analyse, inputs=text, outputs=[probabilities, cleaned])
    return page


def create_app(classifier):
    """Build the whole server around a classifier. The tests pass a fake one, so they need no model."""
    app = FastAPI(title="Hinglish Sentiment API")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/predict", response_model=PredictResponse)
    def predict(request: PredictRequest):
        try:
            return classifier.predict(request.text)
        except ValueError as error:                    # nothing left after cleaning, e.g. "#"
            raise HTTPException(status_code=422, detail=str(error))

    # The web page lives at "/". It is added last, so the routes above keep working.
    return gr.mount_gradio_app(app, create_page(classifier), path="/")


def main():
    parser = argparse.ArgumentParser(description="Hinglish sentiment demo (FastAPI + Gradio).")
    parser.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to allow other computers to connect")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    print("loading the model ...", flush=True)
    uvicorn.run(create_app(load_classifier()), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
