"""Tests for src/check_annotations.py and the sampling helper of src/make_annotation_samples.py."""

import os
import sys

import pandas as pd

# Make `src/` importable when running pytest from the project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from check_annotations import category_is_valid, check_categories, check_labels, needs_note  # noqa: E402
from make_annotation_samples import allocate  # noqa: E402


def test_labels_accept_the_three_labels_ignoring_case_and_spaces_and_report_the_rest():
    df = pd.DataFrame({"row": ["1", "2", "3", "4"], "my_label": ["negative", " Positive ", "", "happy"]})
    problems = []
    assert check_labels(df, problems) == 3                      # three cells are filled in
    assert any("empty" in p and "row 3" in p for p in problems)
    assert any("row 4" in p and "happy" in p for p in problems)
    assert not any("row 1" in p or "row 2" in p for p in problems)


def test_categories_from_the_list_or_new_prefix_or_combined():
    assert category_is_valid("NOISE") and category_is_valid("sarc") and category_is_valid("SARC/KNOW")
    assert category_is_valid("NEW:HINDI_SLANG")
    assert not category_is_valid("NEW:") and not category_is_valid("SLANG") and not category_is_valid("")


def test_other_and_new_categories_need_a_note():
    assert needs_note("OTHER") and needs_note("NEW:X") and needs_note("NOISE/OTHER")
    assert not needs_note("NOISE")
    df = pd.DataFrame({"row": ["1", "2", "3"], "category": ["OTHER", "NOISE", "oops"], "notes": ["", "", ""]})
    problems = []
    assert check_categories(df, problems) == 3
    assert any("row 1" in p and "note" in p for p in problems)
    assert any("row 3" in p and "oops" in p for p in problems)
    assert not any("row 2" in p for p in problems)


def test_allocate_keeps_the_label_mix_and_adds_up_to_the_total():
    counts = pd.Series({"negative": 891, "neutral": 1128, "positive": 981})     # the validation counts
    sizes = allocate(counts, 50)
    assert sizes.sum() == 50
    assert sizes.to_dict() == {"negative": 15, "neutral": 19, "positive": 16}
