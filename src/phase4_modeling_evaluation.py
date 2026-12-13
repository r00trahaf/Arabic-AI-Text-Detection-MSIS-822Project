"""phase4_modeling_evaluation.py
"""

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import sparse

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC

# ============================================================
# 1. Configuration & Paths (Matching Phases 1–3)
# ============================================================

BASE_DIR = Path("/content")
DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
FIGURES_DIR = BASE_DIR / "reports" / "figures"
METRICS_DIR = BASE_DIR / "reports" / "metrics"

DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")

# ============================================================
# 2. Load Engineered Splits & Feature Matrices from Phase 3
# ============================================================

train_df = pd.read_csv(DATA_DIR / "train_features.csv", encoding="utf-8-sig")
val_df = pd.read_csv(DATA_DIR / "val_features.csv", encoding="utf-8-sig")
test_df = pd.read_csv(DATA_DIR / "test_features.csv", encoding="utf-8-sig")

for split_df in (train_df, val_df, test_df):
    if "target" not in split_df.columns and "label" in split_df.columns:
        split_df["target"] = split_df["label"].map({"Human": 0, "AI": 1})
    if "raw_text" not in split_df.columns and "text" in split_df.columns:
        split_df["raw_text"] = split_df["text"]

y_train = train_df["target"].values
y_val = val_df["target"].values
y_test = test_df["target"].values

X_train_stylo = np.load(DATA_DIR / "X_train_stylo.npy")
X_val_stylo = np.load(DATA_DIR / "X_val_stylo.npy")
X_test_stylo = np.load(DATA_DIR / "X_test_stylo.npy")

X_train_tfidf = sparse.load_npz(DATA_DIR / "X_train_tfidf.npz")
X_val_tfidf = sparse.load_npz(DATA_DIR / "X_val_tfidf.npz")
X_test_tfidf = sparse.load_npz(DATA_DIR / "X_test_tfidf.npz")

# Combine TF-IDF sparse features + scaled stylometric / BERT features
X_train = sparse.hstack([X_train_tfidf, sparse.csr_matrix(X_train_stylo)]).tocsr()
X_val = sparse.hstack([X_val_tfidf, sparse.csr_matrix(X_val_stylo)]).tocsr()
X_test = sparse.hstack([X_test_tfidf, sparse.csr_matrix(X_test_stylo)]).tocsr()

# ============================================================
# 3. Task 4.1: Baseline Model (Logistic Regression)
# ============================================================

print("=== Task 4.1: Training Baseline Model (Logistic Regression) ===")
baseline_lr = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
baseline_lr.fit(X_train, y_train)
val_lr_probs = baseline_lr.predict_proba(X_val)[:, 1]
print(f"Baseline Logistic Regression - Val ROC-AUC: {roc_auc_score(y_val, val_lr_probs):.4f}")

# ============================================================
# 4. Task 4.2: Traditional ML Models (Tuned on Validation Set)
# ============================================================

print("\n=== Task 4.2: Tuning SVM & Random Forest on Validation Set ===")

# 4A. Support Vector Machine (Calibrated LinearSVC for probability / ROC-AUC support)
best_c = 1.0
best_svm_auc = -1.0
best_svm = None

for c_val in [0.1, 0.5, 1.0, 2.0]:
    base_svc = LinearSVC(C=c_val, random_state=42, max_iter=3000)
    clf_svm = CalibratedClassifierCV(base_svc, cv=3)
    clf_svm.fit(X_train, y_train)
    val_probs = clf_svm.predict_proba(X_val)[:, 1]
    auc = roc_auc_score(y_val, val_probs)
    print(f"  SVM (C={c_val}) -> Val ROC-AUC: {auc:.4f}")
    if auc > best_svm_auc:
        best_svm_auc = auc
        best_c = c_val
        best_svm = clf_svm

print(f"Selected Best SVM: C={best_c} (Val ROC-AUC={best_svm_auc:.4f})")

# 4B. Random Forest Classifier
best_rf_cfg = None
best_rf_auc = -1.0
best_rf = None

for n_est in [150, 300]:
    for max_d in [15, 25, None]:
        rf = RandomForestClassifier(
            n_estimators=n_est,
            max_depth=max_d,
            min_samples_split=5,
            n_jobs=-1,
            random_state=42,
        )
        rf.fit(X_train, y_train)
        val_probs = rf.predict_proba(X_val)[:, 1]
        auc = roc_auc_score(y_val, val_probs)
        print(f"  RandomForest (n_estimators={n_est}, max_depth={max_d}) -> Val ROC-AUC: {auc:.4f}")
        if auc > best_rf_auc:
            best_rf_auc = auc
            best_rf_cfg = (n_est, max_d)
            best_rf = rf

print(f"Selected Best Random Forest: {best_rf_cfg} (Val ROC-AUC={best_rf_auc:.4f})")

# ============================================================
# 5. Task 4.3: Deep Learning Model (Feedforward Neural Network)
# ============================================================

print("\n=== Task 4.3: Training Feedforward Neural Network (MLP) ===")
mlp_model = MLPClassifier(
    hidden_layer_sizes=(256, 64),
    activation="relu",
    alpha=1e-4,
    batch_size=64,
    learning_rate_init=1e-3,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=5,
    random_state=42,
)
mlp_model.fit(X_train, y_train)
val_mlp_probs = mlp_model.predict_proba(X_val)[:, 1]
print(f"Feedforward NN (MLP) - Val ROC-AUC: {roc_auc_score(y_val, val_mlp_probs):.4f}")

# ============================================================
# 6. Task 4.4: Evaluation on Held-Out Test Set & Error Analysis
# ============================================================

print("\n=== Task 4.4: Evaluating All Final Models on Held-Out Test Set ===")

models = {
    "Logistic Regression (Baseline)": baseline_lr,
    f"SVM (C={best_c})": best_svm,
    f"Random Forest (est={best_rf_cfg[0]}, d={best_rf_cfg[1]})": best_rf,
    "Feedforward NN (MLP)": mlp_model,
}

results_rows = []
test_predictions = {}
test_probabilities = {}

for name, model in models.items():
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    test_predictions[name] = preds
    test_probabilities[name] = probs

    results_rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, preds),
        "Precision": precision_score(y_test, preds, zero_division=0),
        "Recall": recall_score(y_test, preds, zero_division=0),
        "F1-Score": f1_score(y_test, preds, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, probs),
    })

metrics_df = (
    pd.DataFrame(results_rows)
    .sort_values(by="F1-Score", ascending=False)
    .reset_index(drop=True)
)
print("\n=== Test Set Performance Comparison ===")
print(metrics_df.to_string(index=False))
metrics_df.to_csv(METRICS_DIR / "phase4_test_metrics.csv", index=False, encoding="utf-8-sig")

# Save trained models
for name, model in models.items():
    safe_name = (
        name.lower()
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("=", "")
        .replace(",", "")
    )
    joblib.dump(model, MODELS_DIR / f"{safe_name}.joblib")

# Plot Confusion Matrices for all 4 models
fig, axes = plt.subplots(2, 2, figsize=(13, 10))
axes = axes.flatten()

for idx, (name, preds) in enumerate(test_predictions.items()):
    cm = confusion_matrix(y_test, preds)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred Human (0)", "Pred AI (1)"],
        yticklabels=["True Human (0)", "True AI (1)"],
        ax=axes[idx],
    )
    axes[idx].set_title(f"Confusion Matrix — {name}", fontsize=11, fontweight="bold")

plt.tight_layout()
plt.savefig(FIGURES_DIR / "phase4_confusion_matrices.png", dpi=300)
plt.close(fig)

# Error Analysis on Best Model (by Test F1-Score)
best_model_name = metrics_df.loc[0, "Model"]
best_preds = test_predictions[best_model_name]
best_probs = test_probabilities[best_model_name]

eval_df = test_df.copy()
eval_df["pred_target"] = best_preds
eval_df["pred_prob_ai"] = best_probs
eval_df["error_type"] = np.where(
    (eval_df["target"] == 0) & (eval_df["pred_target"] == 1),
    "False Positive (Human -> AI)",
    np.where(
        (eval_df["target"] == 1) & (eval_df["pred_target"] == 0),
        "False Negative (AI -> Human)",
        "Correct",
    ),
)

errors_df = eval_df[eval_df["error_type"] != "Correct"].copy()
print(f"\n=== Error Analysis for Best Model: {best_model_name} ===")
print(
    f"Total Test Samples: {len(eval_df)} | Total Errors: {len(errors_df)} "
    f"({len(errors_df) / len(eval_df) * 100:.2f}%)"
)
print(errors_df["error_type"].value_counts())

source_col = "model_source" if "model_source" in errors_df.columns else (
    "generator" if "generator" in errors_df.columns else None
)
if source_col:
    fn_df = errors_df[errors_df["error_type"] == "False Negative (AI -> Human)"]
    if len(fn_df) > 0:
        print(f"\nFalse Negatives breakdown by {source_col}:")
        print(fn_df[source_col].value_counts())

print("\nError Patterns (Mean Stylometric Features by Error Type):")
stylo_summary_cols = [
    c for c in [
        "f10_avg_word_length",
        "f32_double_quotes_count",
        "f54_foreign_letters_count",
        "f76_passive_voice_sentences",
        "f98_bert_cls_log10",
    ]
    if c in eval_df.columns
]
if stylo_summary_cols:
    print(eval_df.groupby("error_type")[stylo_summary_cols].mean().round(4))

print("\nSample Misclassified Abstracts (Top 5 Highest Confidence Errors):")
top_errors = (
    errors_df.assign(
        confidence_err=np.where(
            errors_df["pred_target"] == 1,
            errors_df["pred_prob_ai"],
            1 - errors_df["pred_prob_ai"],
        )
    )
    .sort_values(by="confidence_err", ascending=False)
    .head(5)
)

for _, row in top_errors.iterrows():
    print("-" * 60)
    src_val = row[source_col] if source_col else "N/A"
    print(
        f"Error Type: {row['error_type']} | {source_col or 'Source'}: {src_val} "
        f"| Prob(AI): {row['pred_prob_ai']:.3f}"
    )
    print(f"Text Snippet: {str(row['raw_text'])[:220]}...")

errors_df.to_csv(METRICS_DIR / "phase4_error_analysis.csv", index=False, encoding="utf-8-sig")
print("Phase 4 completed successfully.")
