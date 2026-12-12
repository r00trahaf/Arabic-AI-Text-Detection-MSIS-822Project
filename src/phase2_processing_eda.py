"""
Phase 2: Arabic Text Preprocessing and Exploratory Data Analysis
"""

import re
import warnings
from collections import Counter
from pathlib import Path  
import matplotlib.pyplot as plt  
import nltk  
import pandas as pd  
import seaborn as sns  
from nltk.corpus import stopwords
from nltk.stem.isri import ISRIStemmer
from nltk.util import ngrams
from wordcloud import WordCloud  

warnings.filterwarnings("ignore", category=UserWarning)
sns.set_theme(style="whitegrid", palette="muted")

# ---------------------------------------------------------
# 1. Configuration 
# ---------------------------------------------------------

BASE_DIR = Path("/content")
DATA_PATH = (
    BASE_DIR / "data/processed/"
    "from_title_and_content_classification.csv"
)

OUTPUT_DIR = BASE_DIR / "data/processed"
FIGURE_DIR = BASE_DIR / "reports/figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
TOP_N = 20

# ---------------------------------------------------------
# 2. Arabic Text Preprocessing 
# ---------------------------------------------------------

nltk.download("stopwords", quiet=True)

stemmer = ISRIStemmer()

arabic_stopwords = set(stopwords.words("arabic"))


def normalize_arabic(text: str) -> str:
   
    text = str(text)
    text = re.sub(r"[\u064B-\u065F\u0670\u06D6-\u06ED]", "", text)
    text = re.sub(r"[إأآٱ]", "ا", text)
    text = text.replace("ى", "ي")
    text = text.replace("ـ", "")
    return text


normalized_stopwords = {
    normalize_arabic(word) for word in arabic_stopwords
}


def tokenize_arabic(text: str) -> list[str]:
    return re.findall(r"[\u0621-\u063A\u0641-\u064A\u0671-\u06D3]+", text)


def clean_text_nostem(text: str) -> str:
   
    normalized_text = normalize_arabic(text)
    tokens = tokenize_arabic(normalized_text)
    filtered_tokens = [
        token for token in tokens
        if token not in normalized_stopwords and len(token) > 1
    ]
    return " ".join(filtered_tokens)


def preprocess_arabic(text: str) -> str:
   
    normalized_text = normalize_arabic(text)
    tokens = tokenize_arabic(normalized_text)
    tokens = [
        token for token in tokens
        if token not in normalized_stopwords
    ]
    stems = [stemmer.stem(token) for token in tokens]
    return " ".join(stems)


# ---------------------------------------------------------
# 3. Descriptive Statistics from ORIGINAL Text 
# ---------------------------------------------------------

def calculate_text_statistics(text: str) -> dict:
    text = str(text)
    words = text.split()
    word_lengths = [len(word) for word in words]

    sentences = [
        sentence.strip()
        for sentence in re.split(r"[.!?؟؛]+", text)
        if sentence.strip()
    ]
    sentence_word_counts = [
        len(sentence.split()) for sentence in sentences
    ]
    unique_words = set(words)

    return {
        "character_count": len(text),
        "whitespace_word_count": len(words),
        "average_word_length": (
            sum(word_lengths) / len(word_lengths)
            if word_lengths else 0
        ),
        "sentence_count_estimate": len(sentences),
        "average_sentence_length_estimate": (
            sum(sentence_word_counts) / len(sentence_word_counts)
            if sentence_word_counts else 0
        ),
        "type_token_ratio": (
            len(unique_words) / len(words) if words else 0
        ),
        "punctuation_count_estimate": (
            text.count('"') + text.count("'")
            + text.count(",") + text.count("،")
            + text.count(".")
            + text.count("?") + text.count("؟")
            + text.count("!")
            + text.count(";") + text.count("؛")
        ),
        "latin_letter_count": len(re.findall(r"[A-Za-z]", text)),
        "double_quote_count": text.count('"'),
        "single_quote_count": text.count("'"),
        "comma_count": text.count(",") + text.count("،"),
        "period_count": text.count("."),
        "question_mark_count": text.count("?") + text.count("؟"),
        "exclamation_mark_count": text.count("!"),
        "semicolon_count": text.count(";") + text.count("؛"),
        "tatweel_count": text.count("ـ"),
        "diacritic_count": len(re.findall(r"[\u064B-\u065F\u0670]", text)),
        "line_count": len(text.splitlines()),
        "paragraph_count": len(
            [part for part in re.split(r"\n\s*\n", text.strip()) if part]
        ),
    }


# ---------------------------------------------------------
# 4. Frequency Analysis Helpers 
# ---------------------------------------------------------

def get_tokens(text: str) -> list[str]:
    return tokenize_arabic(normalize_arabic(text))


def frequency_table(texts, n: int = 1) -> pd.DataFrame:
    
    counter = Counter()
    for text in texts:
        tokens = get_tokens(text)
        counter.update(ngrams(tokens, n))

    return pd.DataFrame(
        [
            {"ngram": " ".join(gram), "frequency": count}
            for gram, count in counter.most_common(TOP_N)
        ],
        columns=["ngram", "frequency"],
    )


def plot_comparison(table: pd.DataFrame, title: str, filename: str) -> None:
    if table.empty:
        return

    # مكتبة pandas (.pivot / .fillna / .sort_values): إعادة ترتيب الجدول للمقارنة بين الفئات
    pivot = table.pivot(
        index="ngram", columns="label", values="frequency"
    ).fillna(0)
    pivot = pivot.sort_values(
        by=list(pivot.columns), ascending=False
    ).head(TOP_N)

    ax = pivot.plot(kind="bar", figsize=(12, 6))
    ax.set_title(title)
    ax.set_xlabel("Word or n-gram")
    ax.set_ylabel("Frequency")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / filename, dpi=300)
    plt.close()


# ---------------------------------------------------------
# 5. Visualizations 
# ---------------------------------------------------------

def save_eda_distributions_panel(stats_df: pd.DataFrame) -> None:
   
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    sns.boxplot(data=stats_df, x="label", y="whitespace_word_count", ax=axes[0, 0])
    axes[0, 0].set_title("Word Count Distribution")

    sns.boxplot(data=stats_df, x="label", y="average_sentence_length_estimate", ax=axes[0, 1])
    axes[0, 1].set_title("Average Sentence Length (Words/Sentence)")

    sns.boxplot(data=stats_df, x="label", y="type_token_ratio", ax=axes[1, 0])
    axes[1, 0].set_title("Vocabulary Richness: Type-Token Ratio (TTR)")

    sns.boxplot(data=stats_df, x="label", y="punctuation_count_estimate", ax=axes[1, 1])
    axes[1, 1].set_title("Punctuation Count per Abstract")

    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "phase2_eda_distributions.png", dpi=300)
    plt.close(fig)


def save_wordclouds_panel(df: pd.DataFrame) -> None:
 
    labels = list(df["label"].unique())
    if not labels:
        return

    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    fig, axes = plt.subplots(1, len(labels), figsize=(15, 6))
    if len(labels) == 1:
        axes = [axes]

    for ax, label in zip(axes, labels):
        corpus_text = " ".join(
            df.loc[df["label"] == label, "clean_text_nostem"].dropna().astype(str)
        )
        if not corpus_text.strip():
            ax.set_title(f"Word Cloud — {label} (Empty)")
            ax.axis("off")
            continue

        try:
            cloud = WordCloud(
                width=1200,
                height=600,
                background_color="white",
                font_path=font_path,
                collocations=False,
                random_state=RANDOM_SEED,
            ).generate(corpus_text)

            ax.imshow(cloud, interpolation="bilinear")
            ax.set_title(f"Word Cloud — {label}", fontsize=12, fontweight="bold")
            ax.axis("off")
        except (ValueError, OSError) as error:
            ax.set_title(f"Word Cloud — {label} (Skipped)")
            ax.axis("off")
            print(f"Word cloud skipped ({label}): {error}")

    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "phase2_wordclouds.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------
# 6. Main Workflow 
# ---------------------------------------------------------

def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

    if "raw_text" not in df.columns and "text" in df.columns:
        df["raw_text"] = df["text"]
    if "text" not in df.columns and "raw_text" in df.columns:
        df["text"] = df["raw_text"]

    required_columns = {"text", "label"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    if df["text"].isna().any() or df["label"].isna().any():
        raise ValueError("Missing text or label values must be investigated first.")

    df["text"] = df["text"].astype(str)
    df["raw_text"] = df["text"].copy()
    original_text = df["text"].copy()

    print("=" * 60)
    print("PHASE 2: PREPROCESSING AND EDA")
    print("=" * 60)
    print("\nDataset shape:", df.shape)
    print("\nClass distribution:")
    print(df["label"].value_counts())
    print("\nMissing values:")
    print(df[["text", "label"]].isna().sum())
    print("\nExact duplicate text rows:", df["text"].duplicated().sum())
    print(
        "Duplicate text-label pairs:",
        df.duplicated(subset=["text", "label"]).sum(),
    )

    stats = pd.DataFrame(
        df["text"].apply(calculate_text_statistics).tolist()
    )
    stats.insert(0, "label", df["label"].values)

    stats_path = OUTPUT_DIR / "phase2_text_statistics.csv"
    stats.to_csv(stats_path, index=False, encoding="utf-8-sig")

    summary = stats.groupby("label").agg(["mean", "median", "std"])
    summary_path = OUTPUT_DIR / "phase2_statistics_by_class.csv"
    summary.to_csv(summary_path, encoding="utf-8-sig")

    print("\nDescriptive statistics by class:")
    print(summary.round(3))

    df["clean_text_nostem"] = df["text"].apply(clean_text_nostem)
    df["processed_text"] = df["text"].apply(preprocess_arabic)

    assert df["text"].equals(original_text), (
        "The original text column was unexpectedly modified."
    )

    keep_cols = [
        col for col in [
            "source_id", "model_source", "raw_text", "text",
            "clean_text_nostem", "processed_text", "label", "target"
        ]
        if col in df.columns
    ]
    processed_path = OUTPUT_DIR / "from_title_and_content_preprocessed.csv"
    df[keep_cols].to_csv(processed_path, index=False, encoding="utf-8-sig")

    print("\nPreprocessed dataset saved:", processed_path)
    print("Original text preserved:", df["text"].equals(original_text))

    for n, name in [(1, "unigram"), (2, "bigram"), (3, "trigram")]:
        class_tables = []
        for label, group in df.groupby("label"):
            table = frequency_table(group["clean_text_nostem"], n=n)
            table["label"] = label
            class_tables.append(table)

        combined = pd.concat(class_tables, ignore_index=True)
        combined.to_csv(
            OUTPUT_DIR / f"phase2_{name}_frequencies.csv",
            index=False,
            encoding="utf-8-sig",
        )
        plot_comparison(
            combined,
            f"Most Frequent {name.title()}s by Class",
            f"phase2_{name}_comparison.png",
        )

    function_word_rows = []
    for label, group in df.groupby("label"):
        counts = Counter()
        for text in group["text"]:
            counts.update(
                token for token in get_tokens(text)
                if token in normalized_stopwords
            )
        for word, count in counts.most_common(TOP_N):
            function_word_rows.append({
                "label": label,
                "word": word,
                "frequency": count,
            })

    function_words = pd.DataFrame(function_word_rows)
    function_words.to_csv(
        OUTPUT_DIR / "phase2_function_word_frequencies.csv",
        index=False,
        encoding="utf-8-sig",
    )
    if not function_words.empty:
        plot_comparison(
            function_words.rename(columns={"word": "ngram"}),
            "Common Arabic Function Words by Class",
            "phase2_function_words_comparison.png",
        )

    save_eda_distributions_panel(stats)
    save_wordclouds_panel(df)

    key_features = [
        "character_count",
        "whitespace_word_count",
        "average_word_length",
        "sentence_count_estimate",
        "average_sentence_length_estimate",
        "type_token_ratio",
        "punctuation_count_estimate",
    ]
    stats.groupby("label")[key_features].mean().round(3).to_csv(
        OUTPUT_DIR / "phase2_key_eda_summary.csv",
        encoding="utf-8-sig",
    )

    print("\nPhase 2 completed.")
    print("Statistics and processed data:", OUTPUT_DIR)
    print("Figures:", FIGURE_DIR)


if __name__ == "__main__":
    main()
