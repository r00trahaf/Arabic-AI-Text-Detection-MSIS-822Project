# ============================================================
# PHASE 3: FEATURE ENGINEERING & DATA SPLITTING
# ============================================================

import os
import re
import numpy as np
import pandas as pd
import torch
import joblib

from pathlib import Path
from scipy import sparse

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer

from camel_tools.disambig.mle import MLEDisambiguator
from camel_tools.tokenizers.word import simple_word_tokenize

from transformers import (
    AutoTokenizer,
    AutoModelForMaskedLM
)


# ------------------------------------------------------------
# 3.1 Load Preprocessed Dataset
# ------------------------------------------------------------

df = pd.read_csv(
    "data/processed/preprocessed_abstracts.csv"
)

Path("data/processed").mkdir(
    parents=True,
    exist_ok=True
)

Path("models").mkdir(
    parents=True,
    exist_ok=True
)


# ------------------------------------------------------------
# 3.2 Leak-Free 70% / 15% / 15% Data Splitting
#     Grouped by source_id
# ------------------------------------------------------------

gss_temp = GroupShuffleSplit(
    n_splits=1,
    test_size=0.30,
    random_state=42
)

train_idx, temp_idx = next(
    gss_temp.split(
        df,
        df["target"],
        groups=df["source_id"]
    )
)

train_df = (
    df.iloc[train_idx]
    .copy()
    .reset_index(drop=True)
)

temp_df = (
    df.iloc[temp_idx]
    .copy()
    .reset_index(drop=True)
)


# Split remaining 30% equally
# into Validation 15% and Test 15%

gss_val_test = GroupShuffleSplit(
    n_splits=1,
    test_size=0.50,
    random_state=42
)

val_idx, test_idx = next(
    gss_val_test.split(
        temp_df,
        temp_df["target"],
        groups=temp_df["source_id"]
    )
)

val_df = (
    temp_df.iloc[val_idx]
    .copy()
    .reset_index(drop=True)
)

test_df = (
    temp_df.iloc[test_idx]
    .copy()
    .reset_index(drop=True)
)


# Verify zero overlap in source_id
# across the three splits

assert set(train_df["source_id"]).isdisjoint(
    set(val_df["source_id"])
), "Leakage between Train and Val!"

assert set(train_df["source_id"]).isdisjoint(
    set(test_df["source_id"])
), "Leakage between Train and Test!"

assert set(val_df["source_id"]).isdisjoint(
    set(test_df["source_id"])
), "Leakage between Val and Test!"


for split_name, split_data in [
    ("Train (70%)", train_df),
    ("Validation (15%)", val_df),
    ("Test (15%)", test_df)
]:

    ai_ratio = (
        split_data["target"].mean() * 100
    )

    print(
        f"{split_name:18s} | "
        f"Samples: {len(split_data):5d} | "
        f"AI Ratio: {ai_ratio:.2f}%"
    )


# ------------------------------------------------------------
# 3.3 Feature #76: Passive Voice Sentences
#     CAMeL Tools + MLE Disambiguation
# ------------------------------------------------------------

passive_disambiguator = MLEDisambiguator.pretrained(
    "calima-msa-r13"
)

SENTENCE_SPLIT_REGEX = re.compile(
    r"[.!؟?؛\n]+"
)

ARABIC_DIACRITICS_REGEX = re.compile(
    r"[\u064B-\u065F\u0670\u0640]"
)

PERIPHRASTIC_PASSIVE_AUXILIARIES = {
    "تم",
    "يتم",
    "تتم",
    "جرى",
    "يجري",
    "تجري"
}


def _normalize_for_auxiliary_check(token: str) -> str:

    return ARABIC_DIACRITICS_REGEX.sub(
        "",
        str(token)
    ).strip()


def _top_morph_analysis(disambiguated_word):
    """
    Return CAMeL's top-ranked analysis.
    Return an empty dictionary if unavailable.
    """

    if getattr(
        disambiguated_word,
        "analyses",
        None
    ):

        top = disambiguated_word.analyses[0]

        return getattr(
            top,
            "analysis",
            {}
        ) or {}

    return {}


def _sentence_has_passive_construction(
    sentence: str
) -> bool:

    tokens = simple_word_tokenize(sentence)

    if not tokens:
        return False

    disambiguated = (
        passive_disambiguator.disambiguate(tokens)
    )

    analyses = [
        _top_morph_analysis(item)
        for item in disambiguated
    ]

    # Main morphological route:
    # pos = verb and vox = p

    if any(
        analysis.get("pos") == "verb"
        and analysis.get("vox") == "p"
        for analysis in analyses
    ):

        return True

    # Supplementary route for common
    # periphrastic passive forms

    for i in range(len(tokens) - 1):

        auxiliary = (
            _normalize_for_auxiliary_check(
                tokens[i]
            )
        )

        next_analysis = (
            analyses[i + 1]
            if i + 1 < len(analyses)
            else {}
        )

        if (
            auxiliary
            in PERIPHRASTIC_PASSIVE_AUXILIARIES
            and next_analysis.get("pos") == "noun"
        ):

            return True

    return False


# ------------------------------------------------------------
# 3.4 Extract Assigned Stylometric Features
#     Features #10, #32, #54 and #76
# ------------------------------------------------------------

def extract_assigned_stylometric_features(
    text: str
) -> pd.Series:

    raw = str(text)

    # Feature #10:
    # Average word length

    words = [
        word
        for word in raw.split()
        if len(word) > 0
    ]

    f10_avg_word_len = (
        float(np.mean([len(word) for word in words]))
        if words else 0.0
    )


    # Feature #32:
    # Number of double quotes

    f32_double_quotes = len(
        re.findall(
            r'["“”«»]',
            raw
        )
    )


    # Feature #54:
    # Number of foreign letters

    f54_foreign_letters = len(
        re.findall(
            r"[A-Za-z]",
            raw
        )
    )


    # Feature #76:
    # Number of passive-voice sentences

    sentences = [
        sentence.strip()
        for sentence in SENTENCE_SPLIT_REGEX.split(raw)
        if sentence.strip()
    ]

    f76_passive_sentences = sum(
        1
        for sentence in sentences
        if _sentence_has_passive_construction(
            sentence
        )
    )


    return pd.Series(
        [
            f10_avg_word_len,
            f32_double_quotes,
            f54_foreign_letters,
            f76_passive_sentences
        ],
        index=[
            "f10_avg_word_length",
            "f32_double_quotes_count",
            "f54_foreign_letters_count",
            "f76_passive_voice_sentences"
        ]
    )


stylo_cols = [
    "f10_avg_word_length",
    "f32_double_quotes_count",
    "f54_foreign_letters_count",
    "f76_passive_voice_sentences"
]


# Apply features to Train, Validation and Test

for split_data in [
    train_df,
    val_df,
    test_df
]:

    split_data[stylo_cols] = (
        split_data["raw_text"]
        .apply(extract_assigned_stylometric_features)
    )


print(
    "=== Assigned Stylometric Features Summary ==="
)

print(
    train_df.groupby("label")[stylo_cols]
    .agg(["mean", "median", "max"])
    .round(3)
)


# ------------------------------------------------------------
# 3.5 Feature #98: BERT [CLS] Token Probability
#     Using Pre-trained AraBERT MLM
# ------------------------------------------------------------

MODEL_NAME = (
    "aubmindlab/bert-base-arabertv02"
)

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(
    f"Loading {MODEL_NAME} "
    f"on device: {device} ..."
)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

bert_mlm = AutoModelForMaskedLM.from_pretrained(
    MODEL_NAME
).to(device)

bert_mlm.eval()

cls_token_id = tokenizer.cls_token_id


@torch.no_grad()
def compute_bert_cls_probability(
    texts,
    batch_size=32,
    max_length=256
):

    cls_probs = []

    for start in range(
        0,
        len(texts),
        batch_size
    ):

        batch_texts = texts[
            start:start + batch_size
        ]

        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        ).to(device)

        outputs = bert_mlm(**encoded)

        cls_logits = outputs.logits[:, 0, :]

        probs = torch.softmax(
            cls_logits,
            dim=-1
        )

        batch_cls_probs = (
            probs[:, cls_token_id]
            .cpu()
            .numpy()
        )

        cls_probs.extend(
            batch_cls_probs.tolist()
        )

    return np.array(
        cls_probs,
        dtype=np.float64
    )


# Extract Feature #98 for each split

for name, split_data in [
    ("Train", train_df),
    ("Validation", val_df),
    ("Test", test_df)
]:

    print(
        f"Extracting Feature #98 "
        f"for {name} set..."
    )

    probs_arr = compute_bert_cls_probability(
        split_data["raw_text"].tolist()
    )

    split_data["f98_bert_cls_prob"] = probs_arr

    split_data["f98_bert_cls_log10"] = np.log10(
        np.clip(
            probs_arr,
            1e-30,
            1.0
        )
    )


# Five assigned features used in modeling
all_assigned_features = (
    stylo_cols + ["f98_bert_cls_prob"]
)


print(
    "\n=== All 5 Assigned Features Summary ==="
)

print(
    train_df.groupby("label")[all_assigned_features]
    .agg(["mean", "std"])
    .round(6)
)

print(
    "\n=== Feature #98 Log10 Summary ==="
)

print(
    train_df.groupby("label")[
        ["f98_bert_cls_log10"]
    ]
    .agg(["mean", "median", "std"])
    .round(4)
)


# ------------------------------------------------------------
# 3.6 Standardize the Five Assigned Features
#     Fit on Train only
# ------------------------------------------------------------

scaler = StandardScaler()

X_train_stylo = scaler.fit_transform(
    train_df[all_assigned_features]
)

X_val_stylo = scaler.transform(
    val_df[all_assigned_features]
)

X_test_stylo = scaler.transform(
    test_df[all_assigned_features]
)


# ------------------------------------------------------------
# 3.7 TF-IDF Feature Extraction
#     Fit vocabulary on Train only
# ------------------------------------------------------------

tfidf = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    sublinear_tf=True
)

X_train_tfidf = tfidf.fit_transform(
    train_df["processed_text"]
)

X_val_tfidf = tfidf.transform(
    val_df["processed_text"]
)

X_test_tfidf = tfidf.transform(
    test_df["processed_text"]
)


# ------------------------------------------------------------
# 3.8 Display Feature Matrix Shapes
# ------------------------------------------------------------

print("\nFeature Matrices Shapes:")

print(
    "Assigned Stylometric Features:"
)

print(
    X_train_stylo.shape,
    X_val_stylo.shape,
    X_test_stylo.shape
)

print(
    "TF-IDF Features:"
)

print(
    X_train_tfidf.shape,
    X_val_tfidf.shape,
    X_test_tfidf.shape
)


# ------------------------------------------------------------
# 3.9 Save Engineered Datasets and Matrices
# ------------------------------------------------------------

train_df.to_csv(
    "data/processed/train_features.csv",
    index=False
)

val_df.to_csv(
    "data/processed/val_features.csv",
    index=False
)

test_df.to_csv(
    "data/processed/test_features.csv",
    index=False
)


np.save(
    "data/processed/X_train_stylo.npy",
    X_train_stylo
)

np.save(
    "data/processed/X_val_stylo.npy",
    X_val_stylo
)

np.save(
    "data/processed/X_test_stylo.npy",
    X_test_stylo
)


sparse.save_npz(
    "data/processed/X_train_tfidf.npz",
    X_train_tfidf
)

sparse.save_npz(
    "data/processed/X_val_tfidf.npz",
    X_val_tfidf
)

sparse.save_npz(
    "data/processed/X_test_tfidf.npz",
    X_test_tfidf
)


# Save fitted transformers
joblib.dump(
    scaler,
    "models/stylometric_scaler.joblib"
)

joblib.dump(
    tfidf,
    "models/tfidf_vectorizer.joblib"
)


print(
    "\nPhase 3 completed successfully!"
)
