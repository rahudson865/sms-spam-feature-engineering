# SMS Spam Feature Engineering and Detection

**Author:** Reese (Reezy) Hudson  
**Tools:** Python, regular expressions, pandas, NumPy, scikit-learn, Matplotlib

## Project overview

This project investigates how unstructured SMS messages can be converted into measurable indicators for spam analysis. It uses regular expressions, tokenization, and word-frequency comparisons to identify patterns that distinguish legitimate messages (ham) from spam. A supplemental baseline classifier demonstrates how these extracted features can support a reproducible machine learning workflow.

The original analysis was completed as undergraduate Applied AI coursework at the University of Tennessee, Knoxville. The repository preserves the original exploratory findings and extends them with a documented dataset loader, revised extraction heuristics, aggregate feature analysis, and held-out classifier evaluation.

## Dataset

The [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms%2Bspam%2Bcollection) contains 5,574 labeled SMS messages, according to its repository listing. Its examples match the saved coursework, although the original lab archive did not include the initial dataset-loading cell. The replacement workflow therefore explicitly uses the UCI release as its reproducible source.

| Field | Description |
|---|---|
| `label` | `ham` for legitimate messages or `spam` for unsolicited messages |
| `message` | Original SMS text |

The dataset is retrieved automatically from UCI when first run. It is available under CC BY 4.0: credit goes to Tiago Almeida and José María Gómez Hidalgo. Although the dataset is publicly available, raw SMS text and extracted phone numbers or URLs are not distributed with this repository.

## Original coursework

The original lab used regular expressions to identify phone-number patterns, URLs, and terms such as *free*, *call*, *claim*, *winner*, *urgent*, and *limited*. Tokenization and word-frequency analysis revealed differences in how these terms appear in spam and legitimate messages.

| Class | Recorded token count |
|---|---:|
| Spam | 9,446 |
| Ham | 37,788 |

### Recorded frequent words

| Spam word | Count | Ham word | Count |
|---|---:|---|---:|
| call | 346 | get | 302 |
| free | 219 | got | 245 |
| txt | 156 | know | 237 |
| mobile | 123 | like | 233 |
| text | 121 | call | 232 |

![Original coursework word-frequency comparison](figures/original_word_frequency.png)

These counts come from the saved lab output and depend on the original tokenizer, whose setup was missing from the archive. The new script implements a documented tokenizer, so its word frequencies may differ.

The findings illustrate why keyword presence alone should not be used to label a message as spam. For example, “call” was common in both classes. Class imbalance and differing message lengths also affect raw frequency comparisons.

## Reproducible pipeline

1. **Load and validate:** retrieve the UCI data, validate its tab-separated structure, and confirm the labels.
2. **Extract indicators:** identify phone-like and URL-like patterns, count selected keywords with word boundaries, and measure message length, word count, digits, uppercase characters, and punctuation.
3. **Analyze patterns:** compare mean features, top tokens, and the percentage of messages containing each indicator by class.
4. **Prevent direct duplication across the split:** remove case- and whitespace-normalized duplicate messages, excluding groups with conflicting labels before splitting.
5. **Evaluate:** use a stratified 80/20 train/test split to compare a majority-class baseline with a balanced logistic regression classifier fitted only to derived numerical features.
6. **Report:** export test-set accuracy, spam precision, recall, F1, macro F1, and confusion matrices.

The revised phone and URL patterns are heuristic candidate detectors; they are not identity validation or link safety checks. They address specific weaknesses of the original patterns, such as matching only the first ten digits of a longer telephone string or recognizing an incomplete URL. Neither the script nor the notebook needs to contact any link found in a message.

### Model evaluation

The classifier is a new repository extension, not part of the recorded original lab. New metrics are generated locally rather than inventing or backdating results. Precision and recall for the minority spam class are especially important because a high accuracy score alone can obscure errors when most messages are legitimate.

## Run locally

Use Python 3.11–3.13.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analyze.py
```

The first run downloads the dataset archive directly from UCI and caches the text locally under `data/`. To use a separately downloaded copy:

```bash
python analyze.py --local data/SMSSpamCollection
```

A UCI dataset ZIP can also be supplied to `--local`.

Run validation tests:

```bash
python -m unittest discover -s tests
```

## Generated outputs

| Output | Description |
|---|---|
| `message_features.csv` | Derived numerical features and labels, without raw text |
| `mean_features_by_label.csv` | Average feature values for spam and ham |
| `indicator_rates.csv` | Share of each class containing extracted indicators |
| `top_words.csv` | Top token counts by class |
| `word_frequency.png` | Vocabulary comparison |
| `indicator_rates.png` | Normalized indicator prevalence |
| `model_metrics.csv` | Held-out model comparison |
| `*_report.json` | Per-class classification metrics |
| `*_confusion.png` | Model confusion matrices |
| `run_summary.json` | Dataset, split, and performance summary |

## Limitations and intended use

The collection is historical and may not represent current messaging behavior. Regular expressions can produce false positives and false negatives, and a small fixed vocabulary of indicators can miss newer spam patterns. Exact normalized deduplication reduces duplicate leakage but does not detect every near-duplicate or paraphrased message. The classifier is intended for educational analysis, not automated enforcement or production messaging security.

## Repository structure

- `notebooks/sms_feature_extraction.ipynb` — original coursework with added setup and redacted message examples
- `figures/` — original visualization and archived numerical findings
- `analyze.py` — reproducible feature engineering and classification workflow
- `docs/model_card.md` — evaluation scope and limitations
- `docs/data_dictionary.md` — derived feature definitions
- `tests/` — validation, extraction, and workflow tests
- `requirements.txt` — lightweight dependencies

Downloaded data and generated outputs remain local and are excluded from Git.

## Reference

Almeida, T., & Hidalgo, J. (2011). [SMS Spam Collection](https://doi.org/10.24432/C5CC84) [Dataset]. UCI Machine Learning Repository. CC BY 4.0.

Original lab objectives and guidance were provided as part of undergraduate Applied AI coursework.
