"""Extract SMS spam indicators, compare class patterns, and evaluate a simple classifier."""
import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import re
from urllib.request import urlopen, Request
from zipfile import ZipFile
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

ROOT = Path(__file__).resolve().parent
SOURCE_URL = "https://archive.ics.uci.edu/static/public/228/sms%2Bspam%2Bcollection.zip"
KEYWORDS = ("free", "call", "claim", "winner", "urgent", "limited")
PHONE = re.compile(r"(?<![\w+])(?:\+?\d[\d(). -]{7,24}\d)(?!\w)")
URL = re.compile(r"(?i)\b(?:https?://|www\.)[\w-]+(?:\.[\w-]+)+(?:[:/?#][^\s<>]*)?")
TOKEN = re.compile(r"[a-z]+", re.IGNORECASE)


def extract_phones(text):
    # Digit boundary and length checks avoid truncating longer UK numbers.
    # These are heuristic candidates, not verified telephone numbers.
    return [m.group() for m in PHONE.finditer(text)
            if 10 <= sum(c.isdigit() for c in m.group()) <= 15]


def extract_urls(text):
    # Candidate detection only: never visit a URL found in an SMS.
    return [m.group().rstrip(".,;!?)]}") for m in URL.finditer(text)]


def count_keywords(text):
    return {word: len(re.findall(rf"\b{re.escape(word)}\b", text, flags=re.I))
            for word in KEYWORDS}


def tokenize_message(text):
    return {"words": [word.lower() for word in TOKEN.findall(text)
                      if word.lower() not in ENGLISH_STOP_WORDS]}


def features(text):
    words = TOKEN.findall(text)
    alpha = sum(c.isalpha() for c in text)
    keywords = count_keywords(text)
    return {"character_count": len(text),
            "word_count": len(words),
            "digit_count": sum(c.isdigit() for c in text),
            "exclamation_count": text.count("!"),
            "uppercase_ratio": sum(c.isupper() for c in text) / max(alpha, 1),
            "phone_candidates": len(extract_phones(text)),
            "url_candidates": len(extract_urls(text)),
            "keyword_count": sum(keywords.values()),
            **{f"keyword_{word}": count for word, count in keywords.items()}}


def parse_sms(raw):
    rows = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        label, sep, text = line.partition("\t")
        label = label.strip().lower()
        if not sep or label not in {"ham", "spam"} or not text.strip():
            raise ValueError("Expected tab-separated ham/spam label and message.")
        rows.append((label, text))
    if not rows:
        raise ValueError("SMS collection is empty.")
    return pd.DataFrame(rows, columns=["label", "message"])


def decode_sms(raw):
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def read_archive(path_or_bytes):
    with ZipFile(path_or_bytes) as z:
        candidates = [n for n in z.namelist() if Path(n).name == "SMSSpamCollection"]
        if not candidates:
            raise ValueError("Dataset ZIP does not include SMSSpamCollection.")
        return decode_sms(z.read(candidates[0]))


def load_sms(local=None):
    if local:
        local = Path(local)
        raw = read_archive(local) if local.suffix.lower() == ".zip" else decode_sms(local.read_bytes())
        return parse_sms(raw)
    cache = ROOT / "data" / "SMSSpamCollection"
    if cache.exists():
        return parse_sms(cache.read_text(encoding="utf-8-sig"))
    print("Downloading UCI SMS Spam Collection...", flush=True)
    with urlopen(Request(SOURCE_URL, headers={"User-Agent": "SMSResearchProject/1.0"}), timeout=60) as response:
        raw = read_archive(BytesIO(response.read()))
    frame = parse_sms(raw)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(raw, encoding="utf-8")
    return frame


def deduplicate(frame):
    clean = frame.copy()
    clean["_key"] = clean["message"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    conflicts = clean.groupby("_key")["label"].nunique()
    clean = clean[~clean["_key"].isin(conflicts[conflicts > 1].index)]
    return clean.drop_duplicates("_key").drop(columns="_key").reset_index(drop=True)


def analyze(frame, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output.mkdir(parents=True, exist_ok=True)
    counts = frame["label"].value_counts()
    if not {"ham", "spam"}.issubset(counts.index):
        raise ValueError("Both labels are required.")
    feature_df = pd.DataFrame([features(text) for text in frame["message"]])
    feature_df["label"] = frame["label"].to_numpy()

    # Export derived values and aggregate metrics, never the message text or matches.
    feature_df.to_csv(output / "message_features.csv", index=False)
    aggregate = feature_df.groupby("label").mean()
    aggregate.to_csv(output / "mean_features_by_label.csv")
    rates = []
    word_rows = []
    for label in ("ham", "spam"):
        selected = feature_df.loc[feature_df["label"] == label]
        for col in ("phone_candidates", "url_candidates", "keyword_count"):
            rates.append((label, col, (selected[col] > 0).mean()))
        counter = Counter(word for text in frame.loc[frame["label"] == label, "message"]
                          for word in tokenize_message(text)["words"] if len(word) > 2)
        for rank, (word, n) in enumerate(counter.most_common(10), 1):
            word_rows.append((label, rank, word, n))
    rate_df = pd.DataFrame(rates, columns=["label", "indicator", "share_of_messages"])
    rate_df.to_csv(output / "indicator_rates.csv", index=False)
    words = pd.DataFrame(word_rows, columns=["label", "rank", "word", "count"])
    words.to_csv(output / "top_words.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, label, color in zip(axes, ("spam", "ham"), ("#76334c", "#345f87")):
        top = words.loc[words["label"] == label]
        ax.barh(top["word"], top["count"], color=color)
        ax.invert_yaxis()
        ax.set(title=label.upper(), xlabel="Word count")
    fig.tight_layout()
    fig.savefig(output / "word_frequency.png", dpi=160)
    plt.close(fig)
    plot = rate_df.pivot(index="indicator", columns="label", values="share_of_messages")
    ax = (100 * plot[["ham", "spam"]]).plot.bar(figsize=(8, 4), color=["#345f87", "#76334c"], rot=0)
    ax.set(ylabel="Messages with indicator (%)", xlabel="", title="Prevalence of extracted indicators")
    ax.figure.tight_layout()
    ax.figure.savefig(output / "indicator_rates.png", dpi=160)
    plt.close(ax.figure)

    # New local baseline: exact text deduplication before a stratified split.
    clean = deduplicate(frame)
    y = clean["label"].map({"ham": 0, "spam": 1}).to_numpy()
    x = pd.DataFrame([features(text) for text in clean["message"]])
    xtrain, xtest, ytrain, ytest = train_test_split(x, y, test_size=.2, random_state=42, stratify=y)
    models = {"majority_baseline": DummyClassifier(strategy="most_frequent"),
              "feature_logistic": make_pipeline(StandardScaler(),
                  LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))}
    metrics = []
    for name, model in models.items():
        model.fit(xtrain, ytrain)
        pred = model.predict(xtest)
        report = classification_report(ytest, pred, labels=[0, 1], target_names=["ham", "spam"],
                                       zero_division=0, output_dict=True)
        (output / f"{name}_report.json").write_text(json.dumps(report, indent=2) + "\n")
        metrics.append({"method": name, "accuracy": report["accuracy"],
                        "spam_precision": report["spam"]["precision"],
                        "spam_recall": report["spam"]["recall"],
                        "spam_f1": report["spam"]["f1-score"],
                        "macro_f1": report["macro avg"]["f1-score"]})
        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay.from_predictions(ytest, pred, labels=[0, 1],
                                                display_labels=["ham", "spam"], cmap="Blues",
                                                colorbar=False, ax=ax)
        ax.set_title(name.replace("_", " ").title())
        fig.tight_layout()
        fig.savefig(output / f"{name}_confusion.png", dpi=160)
        plt.close(fig)
    pd.DataFrame(metrics).to_csv(output / "model_metrics.csv", index=False)
    summary = {"source_messages": len(frame), "source_labels": {k: int(v) for k, v in counts.items()},
               "deduplicated_messages": len(clean), "train_size": len(ytrain), "test_size": len(ytest),
               "models": metrics}
    (output / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, help="Optional UCI dataset ZIP or tab-separated SMSSpamCollection file")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    frame = load_sms(args.local)
    print(f"Analyzing {len(frame):,} messages...", flush=True)
    summary = analyze(frame, args.output)
    print(json.dumps(summary, indent=2))
    print(f"Complete. Outputs saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
