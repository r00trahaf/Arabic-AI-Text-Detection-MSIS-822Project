# ============================================================
# PHASE 1: DATA ACQUISITION & INITIAL DATA ASSESSMENT
# ============================================================

import os
import warnings
import pandas as pd
from datasets import load_dataset

warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# 1.1 Create Project Folder Structure
# ------------------------------------------------------------

project_dirs = [
    "data/raw",
    "data/processed",
    "data/external",
    "notebooks",
    "src",
    "models",
    "reports/figures",
    "reports/presentations",
    "docs"
]

for directory in project_dirs:
    os.makedirs(directory, exist_ok=True)

print("Project directory structure verified.")


# ------------------------------------------------------------
# 1.2 Load Dataset from Hugging Face
# ------------------------------------------------------------

dataset = load_dataset(
    "KFUPM-JRCAI/arabic-generated-abstracts"
)

print("Available dataset splits:", list(dataset.keys()))

# Select only the required split
raw_split_df = dataset[
    "from_title_and_content"
].to_pandas()

# Save the original raw split
raw_split_df.to_csv(
    "data/raw/from_title_and_content_raw.csv",
    index=False
)

print("Raw split shape:", raw_split_df.shape)
print("Columns:", raw_split_df.columns.tolist())


# ------------------------------------------------------------
# 1.3 Transform Wide Format into Long Format
# ------------------------------------------------------------

records = []

# Human abstracts
for idx, row in raw_split_df.iterrows():

    records.append({
        "source_id": idx,
        "model_source": "human",
        "raw_text": row["original_abstract"],
        "label": "Human",
        "target": 0
    })


# AI-generated abstracts
ai_columns = [
    ("allam_generated_abstract", "allam"),
    ("jais_generated_abstract", "jais"),
    ("llama_generated_abstract", "llama"),
    ("openai_generated_abstract", "openai")
]

for col_name, model_name in ai_columns:

    for idx, row in raw_split_df.iterrows():

        records.append({
            "source_id": idx,
            "model_source": model_name,
            "raw_text": row[col_name],
            "label": "AI",
            "target": 1
        })


df = pd.DataFrame(records)


# ------------------------------------------------------------
# 1.4 Initial Data Exploration & Quality Assessment
# ------------------------------------------------------------

print("\n=== Dataset Shape & Data Types ===")

print(
    f"Total samples: {df.shape[0]} rows, "
    f"{df.shape[1]} columns"
)

print(df.dtypes)


# Missing values
print("\n=== Missing Values Check ===")
print(df.isnull().sum())


# Empty or whitespace-only strings
print("\n=== Empty Strings Check ===")

empty_count = (
    df["raw_text"]
    .astype(str)
    .str.strip()
    .eq("")
    .sum()
)

print("Empty strings:", empty_count)


# Duplicate texts
print("\n=== Duplicate Texts Check ===")

exact_dups = df.duplicated(
    subset=["raw_text"]
).sum()

print("Exact duplicate texts:", exact_dups)

if exact_dups > 0:

    print("Duplicate breakdown by label:")

    duplicated_rows = df[
        df.duplicated(
            subset=["raw_text"],
            keep=False
        )
    ]

    print(duplicated_rows["label"].value_counts())


# Target distribution
print("\n=== Target Variable Distribution ===")

class_counts = df["label"].value_counts()

class_props = (
    df["label"]
    .value_counts(normalize=True) * 100
)

balance_df = pd.DataFrame({
    "Count": class_counts,
    "Percentage (%)": class_props.round(2)
})

print(balance_df)


# Generation model distribution
print("\n=== Breakdown by Generation Model ===")

print(df["model_source"].value_counts())


# ------------------------------------------------------------
# 1.5 Save Long-Format Dataset for the Next Phase
# ------------------------------------------------------------

df.to_csv(
    "data/processed/phase1_long_format.csv",
    index=False
)

print(
    "\nPhase 1 completed. "
    "Long-format dataset saved successfully."
)
