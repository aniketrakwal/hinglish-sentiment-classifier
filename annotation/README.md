# Manual annotation (Step 8b)

Two files to fill in by hand. Everything comes from the **validation** set. The files were made by
`python src/make_annotation_samples.py` (fixed seed, so they can be recreated).

| File | Tweets | What it is |
|------|--------|------------|
| `blind_sample.csv` | 50 | Random validation tweets, same label mix as validation. No gold label, no model output. |
| `blind_key.csv` | 50 | The official labels of those 50 tweets. **Do not open it until `blind_sample.csv` is completely labelled.** |
| `error_sample.csv` | 80 | Tweets that HingRoBERTa (full fine-tune, seed 42) got wrong: 10 for each of the 6 (true -> predicted) types + the 20 most confident remaining errors. None of them is in the blind sample. |

## How to work

1. **Blind sample first.** Open `blind_sample.csv`, read each `text` and write your own label in `my_label`. Do not
   look at `blind_key.csv`, at the error file, or at any model output before you are done.
2. **Error sample second.** Fill in `my_label` first, ideally with the columns `gold_label`, `predicted`, `confidence`
   and the `*_pred` columns hidden (in Excel: select the columns, right-click, Hide), so that the official label does not
   influence you. Then show them again and fill in `category` (and `notes` where needed).
3. Run `python src/check_annotations.py` to see what is still missing or misspelled. Fix and repeat until it says OK.

## Allowed labels (`my_label`)

`negative`, `neutral`, `positive` (lower case, one per tweet; capital letters and spaces around the word are ignored).

## Categories (`category`, error sample only)

Pick the ONE category that best explains why the model and the official label disagree (if two fit equally well,
write them with a `/`, for example `SARC/KNOW`).

| Category | Meaning |
|----------|---------|
| `NOISE` | The official label looks wrong to you. |
| `AMBIG` | The tweet could honestly be labelled either way. |
| `SARC` | Sarcasm or irony: the literal words say the opposite of the intended sentiment. |
| `MIXED` | Both positive and negative content in the same tweet. |
| `STANCE` | The sentiment depends on the target or stance (who is praised or attacked, which side the writer is on). |
| `CONV` | Dataset convention, for example greetings or birthday wishes labelled neutral. |
| `KNOW` | Needs world, political or cultural knowledge that is not in the tweet. |
| `EMPTY` | Too little content to judge (only a mention, a link, a name or an emoji). |
| `MODEL` | The sentiment is clear and the model simply missed it. |
| `OTHER` | None of the above: explain in `notes`. |

If you need a category that is not in the list, write it as `NEW:YOUR_NAME` (for example `NEW:HINDI_SLANG`) and
explain it in `notes`. `OTHER` and every `NEW:` category need a note.

## Columns of `error_sample.csv`

`row`, `id`, `text` (original text from the dataset), `cleaned_text` (what the models saw after `clean_text`),
`gold_label` (official label), `predicted` (HingRoBERTa seed 42), `confidence` (its probability for `predicted`),
`tfidf_pred`, `bilstm_pred`, `muril_pred` (predictions of other systems; BiLSTM and MuRIL are seed 42),
`wrong_for_all_models` (`yes` if TF-IDF, BiLSTM, MuRIL, XLM-R and HingRoBERTa were all wrong),
then your columns `my_label`, `category`, `notes`.

## Saving

The files are UTF-8 with a BOM so that Excel shows Hindi and emoji correctly. When you save in Excel choose
**CSV UTF-8 (Comma delimited) (*.csv)**. The plain "CSV (Comma delimited)" option destroys Hindi and emoji.
