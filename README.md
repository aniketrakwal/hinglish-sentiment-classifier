# Hinglish Sentiment Classifier

Classifies Hinglish (Hindi-English code-mixed) tweets as **positive**, **neutral** or **negative**.
It compares a TF-IDF baseline, a BiLSTM and three fine-tuned transformers on the same data splits, and serves
the final model through a web page and an API.

![The demo: a Hinglish sentence, the predicted sentiment and the cleaned text](app/screenshot.png)

**Main results**

- Fine-tuned HingRoBERTa reaches **0.744 macro-F1** on the test set, 5.9 points above TF-IDF + Logistic Regression.
- Pre-training on Hinglish matters: HingRoBERTa beats XLM-R, which has the same architecture, by 3.9 points on validation.
- LoRA trains 0.42% of the parameters and scores **0.752**, about the same as full fine-tuning. The saved weights shrink
  from 1,061 MB to 4.5 MB, and peak GPU memory from 2.29 to 1.17 GiB.
- All transformers were trained on a laptop GPU with 4 GB of memory.

## Results

Macro-F1, mean ± standard deviation over 3 seeds (TF-IDF is deterministic). Every choice was made on validation, and
only the chosen setups were run on the test set.

| Model | Validation | Test | Test 95% CI |
|-------|-----------:|-----:|:-----------:|
| Always "neutral" | 0.182 | 0.179 | |
| BiLSTM | 0.587 ± 0.005 | 0.632 ± 0.002 | 0.618 – 0.645 |
| TF-IDF + Logistic Regression | 0.623 | 0.685 | 0.668 – 0.701 |
| XLM-R | 0.641 ± 0.004 | not run | |
| MuRIL | 0.645 ± 0.003 | not run | |
| HingRoBERTa, full fine-tune | **0.680 ± 0.003** | 0.744 ± 0.007 | 0.730 – 0.759 |
| HingRoBERTa, LoRA r=16 | 0.677 ± 0.004 | **0.752 ± 0.001** | 0.738 – 0.766 |

How to read this table:

- **The lead over TF-IDF and XLM-R is clear.** In a paired bootstrap, the 95% interval of the difference stays above 0:
  +0.041 to +0.073 over TF-IDF and +0.026 to +0.050 over XLM-R (both on validation).
- **LoRA is not proven better than full fine-tuning.** It is slightly ahead on test and slightly behind on validation.
- **Every model scores 4 to 7 points higher on test than on validation.** The texts of both splits look alike,
  so the likely cause is that the test labels are easier to predict. Compare models within one column only.
- **Neutral is the hardest class.** Its test F1 is 0.68 with LoRA, against 0.78 for negative and 0.80 for positive.

SemEval-2020 ranked systems by *weighted* F1, and the best of 61 teams reached 0.750
([overview paper](https://aclanthology.org/2020.semeval-1.100/)). On that metric LoRA r=16 scores 0.748 and the full
fine-tune 0.740. This is only for orientation: HingRoBERTa did not exist during the competition.

[results.md](results.md) has the full numbers, confidence intervals, calibration and the validation/test investigation.

## Dataset

[SentiMix](https://doi.org/10.5281/zenodo.3974927) (SemEval-2020 Task 9, Hinglish part, CC BY 4.0), 20,000 tweets:

| Split | Tweets | Negative | Neutral | Positive |
|-------|-------:|---------:|--------:|---------:|
| Train | 14,000 | 4,102 | 5,264 | 4,634 |
| Validation | 3,000 | 890 | 1,128 | 982 |
| Test | 3,000 | 900 | 1,100 | 1,000 |

The raw test file has broken text encoding (`ðŸ˜…` instead of 😅) in 2,119 of its 3,000 tweets. In 598 of them an emoji
was damaged; most of the others only had a broken `…` or quotation mark. `src/load_data.py` repairs this.

## How it works

```
raw files -> load_data.py -> train / val / test CSV -> clean_text() -> model -> evaluation
             (parse, repair                            (the same for
              encoding)                                 every model)
```

1. **One cleaning function.** `clean_text()` in `src/preprocess.py` replaces links and mentions with `http` and `@user`,
   lowercases, shortens stretched words (`bahuttt` to `bahutt`) and separates emoji.
2. **Baseline.** Character n-grams (2 to 5) with Logistic Regression. They cope well with varying spellings such as
   *nahi / nhi / nai*.
3. **BiLSTM.** Word embeddings trained from scratch in PyTorch. It stays below the baseline.
4. **Transformers.** To fit 278M parameters into 4 GB: frozen word embeddings, mixed precision, gradient checkpointing
   and gradient accumulation (16 x 2).
5. **LoRA.** Adapters on the attention query and value matrices, plus the classification head.

## Set up

Tested with Python 3.13 on Windows 11. Run everything from the project root.

```bash
python -m venv venv
venv\Scripts\activate                # Linux / macOS: source venv/bin/activate

# With an NVIDIA GPU, install the CUDA build of PyTorch first:
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Download the data (a mirror with the original file names) and build the splits:

```bash
python -c "from huggingface_hub import snapshot_download as d; d('RTT1/SentiMix', repo_type='dataset', allow_patterns='*.txt', local_dir='data/raw')"

python src/load_data.py --train data/raw/train_14k_split_conll.txt --val data/raw/dev_3k_split_conll.txt --test data/raw/Hindi_test_unalbelled_conll_updated.txt --test_labels data/raw/test_labels_hinglish.txt
```

Run the tests (they need neither the data nor a trained model):

```bash
python -m pytest
```

## Demo

The trained weights are not in this repository, so train the demo model once. This needs an NVIDIA GPU and took about
10 minutes on an RTX 3050 Laptop:

```bash
python src/train_transformer.py --model l3cube-pune/hing-roberta --lora --r 16 --lr 2e-4 --seed 44
```

Then start the server. It runs on the CPU too:

```bash
python app/main.py
```

- Web page: <http://127.0.0.1:8000>
- API documentation: <http://127.0.0.1:8000/docs>

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"text": "yaar ye movie bahut acchi thi!!"}'
```

```json
{
  "label": "positive",
  "confidence": 0.788,
  "probabilities": {"negative": 0.003, "neutral": 0.209, "positive": 0.788},
  "cleaned_text": "yaar ye movie bahut acchi thi !!",
  "truncated": false
}
```

(Numbers shortened.) For a single prediction without a server: `python src/predict.py "yaar ye movie bahut acchi thi!!"`

The dataset stores tweets already split into tokens (`awesome !!`, `# Hit`), but people type `awesome!!` and `#Hit`.
`split_like_dataset()` in `src/predict.py` converts typed text first, so the model sees the format it was trained on.

## Reproduce the experiments

| Step | Command | Time |
|------|---------|------|
| Baseline | `python src/train_ml.py` | about 2 min, CPU |
| BiLSTM vs LSTM | `python src/train_lstm.py` | about 25 min, CPU |
| 3 transformers x 3 seeds | `python src/run_transformers.py` | about 75 min, GPU |
| Choose the winner, then test it | `python src/compare_transformers.py`, then `python src/evaluate_winner.py` | a few min |
| LoRA, 7 runs | `python src/run_lora.py` | about 90 min, GPU |
| Choose the LoRA setup, then test it | `python src/compare_lora.py`, then `python src/evaluate_lora.py` | a few min |
| Save all predictions | `python src/collect_predictions.py` | about 15 min, GPU |
| Statistics | `python src/bootstrap.py`, `python src/calibration.py`, `python src/val_test_gap.py` | about 1 min each, CPU |

`run_transformers.py` and `run_lora.py` skip runs whose result files are already in `results/`. Delete or move those
files to train again.

## Project structure

```
app/          demo: FastAPI + Gradio (main.py)
configs/      settings of the demo
data/         raw files and processed splits (not in git)
notebooks/    exploratory data analysis
results/      scores, saved predictions, logs and figures
src/          parsing, cleaning, training, evaluation, prediction
tests/        pytest tests
```

## Limitations

- About 1 in 4 test tweets is classified wrongly.
- The confidence is a weak warning sign: on validation, HingRoBERTa is on average 80% sure when it is right and still
  72% sure when it is wrong.
- The model only knows tweets. Longer or more formal text was not tested, and only the first 64 tokens are used.
- About 12% of the test tweets are misclassified by all four systems compared. Some of these may be labelling errors.

## References

- Patwa et al. (2020), [SemEval-2020 Task 9: Overview of Sentiment Analysis of Code-Mixed Tweets](https://aclanthology.org/2020.semeval-1.100/)
- Models: [HingRoBERTa](https://huggingface.co/l3cube-pune/hing-roberta), [MuRIL](https://huggingface.co/google/muril-base-cased), [XLM-R](https://huggingface.co/FacebookAI/xlm-roberta-base)
- Hu et al. (2021), [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
