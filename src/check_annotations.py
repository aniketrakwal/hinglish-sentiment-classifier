"""Check that the hand-made annotation files are complete and correctly filled in.

    python src/check_annotations.py

Only checks the files (empty cells, spelling of labels and categories). It does NOT analyse the
annotations. Exit code 0 = everything OK, 1 = something to fix.
"""

import os
import re
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

ANNOTATION_DIR = "annotation"
LABELS = ["negative", "neutral", "positive"]
CATEGORIES = ["NOISE", "AMBIG", "SARC", "MIXED", "STANCE", "CONV", "KNOW", "EMPTY", "MODEL", "OTHER"]
NEW_PREFIX = "NEW:"                       # a category that is not in the list must start with this
NEEDS_NOTE = {"OTHER"}                    # OTHER and every NEW:... category need a note
EXPECTED_ROWS = {"blind_sample.csv": 50, "error_sample.csv": 80}


def read_csv(name):
    # utf-8-sig also reads files without a BOM. dtype=str and keep_default_na=False keep empty cells as ""
    return pd.read_csv(os.path.join(ANNOTATION_DIR, name), dtype=str, keep_default_na=False, encoding="utf-8-sig")


def clean_cell(value):
    return value.strip()


def rows_text(rows):
    """'row 3, row 7, ...' (at most 15 shown)."""
    shown = ", ".join(f"row {r}" for r in rows[:15])
    return shown + (f" ... ({len(rows)} in total)" if len(rows) > 15 else "")


def check_labels(df, problems):
    """my_label must be negative / neutral / positive (capital letters and spaces around it are ignored)."""
    values = df["my_label"].apply(clean_cell)
    empty = df.loc[values == "", "row"].tolist()
    wrong = df.loc[(values != "") & ~values.str.lower().isin(LABELS)]
    if empty:
        problems.append(f"my_label is empty for {len(empty)} tweets: {rows_text(empty)}")
    for _, r in wrong.iterrows():
        problems.append(f"row {r['row']}: my_label '{r['my_label']}' is not one of {LABELS}")
    return int((values != "").sum())


def category_is_valid(category):
    """One category, or several joined with '/' or ','. Each part: from the list, or NEW:something."""
    parts = [p.strip() for p in re.split(r"[/,]", category) if p.strip()]
    if not parts:
        return False
    return all(p.upper() in CATEGORIES or (p.upper().startswith(NEW_PREFIX) and len(p) > len(NEW_PREFIX)) for p in parts)


def needs_note(category):
    parts = [p.strip().upper() for p in re.split(r"[/,]", category) if p.strip()]
    return any(p in NEEDS_NOTE or p.startswith(NEW_PREFIX) for p in parts)


def check_categories(df, problems):
    """category must be filled in and valid; OTHER / NEW: categories need a note."""
    values = df["category"].apply(clean_cell)
    empty = df.loc[values == "", "row"].tolist()
    if empty:
        problems.append(f"category is empty for {len(empty)} tweets: {rows_text(empty)}")
    for _, r in df[values != ""].iterrows():
        category = clean_cell(r["category"])
        if not category_is_valid(category):
            problems.append(f"row {r['row']}: category '{category}' is not in the list {CATEGORIES} "
                            f"(a new category must start with '{NEW_PREFIX}')")
        elif needs_note(category) and clean_cell(r["notes"]) == "":
            problems.append(f"row {r['row']}: category '{category}' needs an explanation in notes")
    return int((values != "").sum())


def check_file(name, with_categories):
    problems = []
    df = read_csv(name)
    if len(df) != EXPECTED_ROWS[name]:
        problems.append(f"expected {EXPECTED_ROWS[name]} rows, found {len(df)} (rows deleted or added?)")
    if not df["id"].is_unique:
        problems.append("some ids appear twice")
    filled_labels = check_labels(df, problems)
    print(f"{name}: {filled_labels} of {len(df)} labels filled in", end="")
    if with_categories:
        filled_categories = check_categories(df, problems)
        print(f", {filled_categories} of {len(df)} categories filled in", end="")
    print()
    return problems


def main():
    all_problems = {}
    for name, with_categories in [("blind_sample.csv", False), ("error_sample.csv", True)]:
        path = os.path.join(ANNOTATION_DIR, name)
        if not os.path.exists(path):
            all_problems[name] = [f"{path} not found"]
            continue
        all_problems[name] = check_file(name, with_categories)

    total = sum(len(p) for p in all_problems.values())
    for name, problems in all_problems.items():
        for problem in problems:
            print(f"  [{name}] {problem}")
    if total == 0:
        print("\nOK: both files are complete and correctly filled in.")
    else:
        print(f"\n{total} thing(s) to fix.")
    sys.exit(0 if total == 0 else 1)


if __name__ == "__main__":
    main()
