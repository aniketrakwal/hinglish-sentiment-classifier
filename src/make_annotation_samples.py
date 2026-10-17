"""Prepare the two files for the manual annotation (Step 8b). VALIDATION data only.

    python src/make_annotation_samples.py

Writes (utf-8 with BOM, so Excel shows Hindi and emoji correctly):
  annotation/blind_sample.csv  50 random val tweets, label mix like val. NO gold label, NO predictions.
  annotation/blind_key.csv     the gold labels of those 50 tweets (the answer key: do not open it before labelling)
  annotation/error_sample.csv  80 val tweets that HingRoBERTa (full fine-tune, seed 42) got wrong, none of them in the
                               blind sample: 10 for each of the 6 (true -> predicted) types + the 20 most confident
                               remaining errors, shuffled.
It labels and analyses nothing; the labelling is done by hand.
"""

import os
import sys

import numpy as np
import pandas as pd

from prediction_files import LABELS, load_run
from preprocess import clean_text

sys.stdout.reconfigure(encoding="utf-8")

SEED = 2025                      # fixed: the same files come out on every run
N_BLIND = 50
PER_CONFUSION_TYPE = 10
N_MOST_CONFIDENT = 20
OUT_DIR = "annotation"
ENCODING = "utf-8-sig"           # UTF-8 with a BOM: Excel needs it to display Hindi and emoji correctly


def allocate(counts, total):
    """Split `total` samples over the classes in proportion to `counts` (largest-remainder rounding),
    so that the sample has the same label mix as the full split and the numbers add up to exactly `total`."""
    exact = counts / counts.sum() * total
    sizes = np.floor(exact).astype(int)
    leftover = total - sizes.sum()
    # the classes with the largest fractional parts get the remaining samples
    for label in (exact - sizes).sort_values(ascending=False).index[:leftover]:
        sizes[label] += 1
    return sizes


def make_blind_sample(val, rng_seed):
    """50 random tweets, stratified by gold label. Returns (sample without labels, answer key)."""
    sizes = allocate(val["label"].value_counts().reindex(LABELS), N_BLIND)
    parts = [val[val["label"] == label].sample(n=sizes[label], random_state=rng_seed) for label in LABELS]
    chosen = pd.concat(parts).sample(frac=1, random_state=rng_seed).reset_index(drop=True)   # shuffle the classes together
    sample = pd.DataFrame({"row": range(1, len(chosen) + 1), "id": chosen["id"], "text": chosen["text"], "my_label": ""})
    key = pd.DataFrame({"id": chosen["id"], "gold_label": chosen["label"]})
    return sample, key


def make_error_sample(val, blind_ids, rng_seed):
    """80 validation errors of HingRoBERTa seed 42 (none in the blind sample)."""
    # Predictions of the systems, one table each (rows are in the same order as val.csv)
    runs = {"hing": load_run("hingroberta_full", 42, "val"), "tfidf": load_run("tfidf", None, "val"),
            "bilstm": load_run("bilstm", 42, "val"), "muril": load_run("muril", 42, "val"),
            "xlmr": load_run("xlmr", 42, "val")}
    for table in runs.values():
        assert table["id"].tolist() == val["id"].tolist(), "prediction rows do not line up with val.csv"
    hing = runs["hing"]

    table = pd.DataFrame({
        "id": val["id"], "text": val["text"], "cleaned_text": val["text"].apply(clean_text),
        "gold_label": val["label"], "predicted": hing["predicted_label"],
        "confidence": hing[["prob_negative", "prob_neutral", "prob_positive"]].max(axis=1).round(4),
        "tfidf_pred": runs["tfidf"]["predicted_label"], "bilstm_pred": runs["bilstm"]["predicted_label"],
        "muril_pred": runs["muril"]["predicted_label"],
    })
    # "wrong for all models" = wrong for all 5 systems of the comparison (TF-IDF, BiLSTM, MuRIL, XLM-R, HingRoBERTa)
    wrong_everywhere = np.ones(len(val), dtype=bool)
    for run in runs.values():
        wrong_everywhere &= (run["predicted_label"] != val["label"]).to_numpy()
    table["wrong_for_all_models"] = np.where(wrong_everywhere, "yes", "no")

    errors = table[(table["gold_label"] != table["predicted"]) & ~table["id"].isin(blind_ids)]
    print(f"HingRoBERTa seed 42 errors outside the blind sample: {len(errors)}")

    # 10 random errors of each of the 6 confusion types (true -> predicted)
    stratified = []
    for true in LABELS:
        for predicted in LABELS:
            if true == predicted:
                continue
            of_type = errors[(errors["gold_label"] == true) & (errors["predicted"] == predicted)]
            stratified.append(of_type.sample(n=PER_CONFUSION_TYPE, random_state=rng_seed))
    stratified = pd.concat(stratified)

    # 20 more: the most confident errors that are left
    rest = errors[~errors["id"].isin(stratified["id"])]
    confident = rest.sort_values("confidence", ascending=False).head(N_MOST_CONFIDENT)

    chosen = pd.concat([stratified, confident]).sample(frac=1, random_state=rng_seed).reset_index(drop=True)
    chosen.insert(0, "row", range(1, len(chosen) + 1))
    for column in ["my_label", "category", "notes"]:
        chosen[column] = ""                                   # to be filled in by hand
    return chosen


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    val = pd.read_csv("data/processed/val.csv", dtype=str, keep_default_na=False)

    blind, key = make_blind_sample(val, SEED)
    errors = make_error_sample(val, set(blind["id"]), SEED)
    assert len(blind) == N_BLIND and blind["id"].is_unique
    assert len(errors) == 6 * PER_CONFUSION_TYPE + N_MOST_CONFIDENT and errors["id"].is_unique
    assert not set(errors["id"]) & set(blind["id"])

    blind.to_csv(os.path.join(OUT_DIR, "blind_sample.csv"), index=False, encoding=ENCODING)
    key.to_csv(os.path.join(OUT_DIR, "blind_key.csv"), index=False, encoding=ENCODING)
    errors.to_csv(os.path.join(OUT_DIR, "error_sample.csv"), index=False, encoding=ENCODING)
    print(f"saved {len(blind)} blind tweets (+ key) and {len(errors)} error tweets to {OUT_DIR}/")


if __name__ == "__main__":
    main()
