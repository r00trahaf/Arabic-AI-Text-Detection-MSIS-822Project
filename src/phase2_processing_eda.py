# ============================================================
# PHASE 2: DATA PREPROCESSING & EXPLORATORY DATA ANALYSIS
# ============================================================

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import nltk
from nltk.corpus import stopwords
from nltk.stem.isri import ISRIStemmer

from sklearn.feature_extraction.text import CountVectorizer

warnings_filter = __import__("warnings")
warnings_filter.filterwarnings("ignore")


# ------------------------------------------------------------
# 2.1 Load Phase 1 Dataset
# ------------------------------------------------------------

df = pd.read_csv(
    "data/processed/phase1_long_format.csv"
)

os.makedirs("data/processed", exist_ok=True)
os.makedirs("reports/figures", exist_ok=True)

sns.set_theme(
    style="whitegrid",
    palette="muted"
)


# ------------------------------------------------------------
# 2.2 Prepare Arabic NLP Tools
# ------------------------------------------------------------

nltk.download(
    "stopwords",
    quiet=True
)

arabic_stopwords = set(
    stopwords.words("arabic")
)

stemmer = ISRIStemmer()


# ------------------------------------------------------------
# 2.3 Arabic Text Cleaning for Display
#     Used for Word Clouds and N-grams
# ------------------------------------------------------------

def clean_arabic_for_display(text: str) -> str:

    text = str(text)

    # Remove diacritics and Tatweel
    text = re.sub(
        r"[\u064B-\u065F\u0670\u0640]",
        "",
        text
    )

    # Character normalization
    text = re.sub(
        r"[إأآا]",
        "ا",
        text
    )

    text = re.sub(
        r"ى",
        "ي",
        text
    )

    text = re.sub(
        r"[ؤئ]",
        "ء",
        text
    )

    # Keep Arabic characters and whitespace
    text = re.sub(
        r"[^\u0621-\u064A\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    # Remove stopwords and short tokens
    tokens = [
        word
        for word in text.split()
        if word not in arabic_stopwords
        and len(word) > 1
    ]

    return " ".join(tokens)


# ------------------------------------------------------------
# 2.4 Full Arabic Preprocessing Pipeline
#     Used later by TF-IDF
# ------------------------------------------------------------

def preprocess_arabic_pipeline(text: str) -> str:

    text = str(text)

    # 1. Remove Arabic diacritics and Tatweel
    text = re.sub(
        r"[\u064B-\u065F\u0670\u0640]",
        "",
        text
    )

    # 2. Character normalization
    text = re.sub(
        r"[إأآا]",
        "ا",
        text
    )

    text = re.sub(
        r"ى",
        "ي",
        text
    )

    text = re.sub(
        r"[ؤئ]",
        "ء",
        text
    )

    text = re.sub(
        r"ة",
        "ه",
        text
    )

    # 3. Remove non-Arabic characters,
    #    numbers and punctuation
    text = re.sub(
        r"[^\u0621-\u064A\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    # 4. Tokenization, stopword removal
    #    and ISRI stemming
    tokens = text.split()

    stemmed_tokens = [
        stemmer.stem(token)
        for token in tokens
        if token not in arabic_stopwords
        and len(token) > 1
    ]

    return " ".join(stemmed_tokens)


# ------------------------------------------------------------
# 2.5 Apply Preprocessing Without Modifying Raw Text
# ------------------------------------------------------------

df["clean_text_nostem"] = (
    df["raw_text"].apply(clean_arabic_for_display)
)

df["processed_text"] = (
    df["raw_text"].apply(preprocess_arabic_pipeline)
)


# Inspect original and processed versions
pd.set_option(
    "display.max_colwidth",
    140
)

print(
    df[
        [
            "label",
            "raw_text",
            "clean_text_nostem",
            "processed_text"
        ]
    ].head(3)
)


# ------------------------------------------------------------
# 2.6 Statistical & Lexical EDA
# ------------------------------------------------------------

def extract_eda_metrics(row):

    raw = str(row["raw_text"])

    proc_tokens = str(
        row["processed_text"]
    ).split()

    raw_words = raw.split()

    sentences = [
        sentence.strip()
        for sentence in re.split(
            r"[.؟!؛\n]+",
            raw
        )
        if sentence.strip()
    ]

    num_sentences = max(
        len(sentences),
        1
    )

    char_count = len(raw)

    word_count = len(raw_words)

    avg_word_len = (
        np.mean([len(word) for word in raw_words])
        if raw_words else 0.0
    )

    avg_sent_len = (
        word_count / num_sentences
    )

    ttr = (
        len(set(proc_tokens)) / len(proc_tokens)
        if proc_tokens else 0.0
    )

    diacritics_count = len(
        re.findall(
            r"[\u064B-\u065F\u0670]",
            raw
        )
    )

    tatweel_count = raw.count("\u0640")

    latin_count = len(
        re.findall(r"[A-Za-z]", raw)
    )

    punct_count = len(
        re.findall(
            r"[.,;:!?،؛؟\"\'()\[\]-]",
            raw
        )
    )

    return pd.Series(
        [
            char_count,
            word_count,
            avg_word_len,
            avg_sent_len,
            ttr,
            diacritics_count,
            tatweel_count,
            latin_count,
            punct_count
        ],
        index=[
            "char_count",
            "word_count",
            "avg_word_len",
            "avg_sentence_len",
            "ttr",
            "diacritics_count",
            "tatweel_count",
            "latin_count",
            "punct_count"
        ]
    )


eda_cols = [
    "char_count",
    "word_count",
    "avg_word_len",
    "avg_sentence_len",
    "ttr",
    "diacritics_count",
    "tatweel_count",
    "latin_count",
    "punct_count"
]

df[eda_cols] = df.apply(
    extract_eda_metrics,
    axis=1
)


# Compare Human and AI statistics
print(
    "\n=== Comparative EDA Summary ==="
)

summary_stats = (
    df.groupby("label")[eda_cols]
    .agg(["mean", "median"])
    .round(3)
)

print(summary_stats)


# ------------------------------------------------------------
# 2.7 Visualize Class Distribution
# ------------------------------------------------------------

fig, axes = plt.subplots(
    1, 2,
    figsize=(13.5, 4.8)
)

class_order = ["Human", "AI"]

sns.countplot(
    data=df,
    x="label",
    order=class_order,
    ax=axes[0],
    edgecolor="black",
    linewidth=0.6
)

axes[0].set_title(
    "Target Class Distribution (Human vs. AI)"
)

axes[0].set_xlabel("Class Label")
axes[0].set_ylabel("Number of Abstracts")


sns.countplot(
    data=df,
    x="model_source",
    ax=axes[1],
    edgecolor="black",
    linewidth=0.6
)

axes[1].set_title(
    "Sample Count by Source Model"
)

axes[1].set_xlabel("Source / Generator Model")
axes[1].set_ylabel("Number of Abstracts")

plt.tight_layout()

plt.savefig(
    "reports/figures/phase1_class_distribution.png",
    dpi=300
)

plt.close()


# ------------------------------------------------------------
# 2.8 Save Preprocessed Dataset
# ------------------------------------------------------------

df.to_csv(
    "data/processed/preprocessed_abstracts.csv",
    index=False
)

print(
    "\nPhase 2 completed successfully."
)
