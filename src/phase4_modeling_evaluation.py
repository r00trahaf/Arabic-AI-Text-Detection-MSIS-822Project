# ============================================================
# PHASE 4: MODEL TRAINING, EVALUATION & ERROR ANALYSIS
# ============================================================

import warnings
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from scipy import sparse

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix
)

warnings.filterwarnings("ignore")

Path("reports/figures").mkdir(
    parents=True,
    exist_ok=True
)

Path("reports/metrics").mkdir(
    parents=True,
    exist_ok=True
)

Path("models").mkdir(
    parents=True,
    exist_ok=True
)


# ------------------------------------------------------------
# 4.1 Load Engineered Data from Phase 3
# ------------------------------------------------------------

train_df = pd.read_csv(
    "data/processed/train_features.csv"
)

val_df = pd.read_csv(
    "data/processed/val_features.csv"
)

test_df = pd.read_csv(
    "data/processed/test_features.csv"
)


# Target variables
y_train = train_df["target"].values
y_val = val_df["target"].values
y_test = test_df["target"].values


# Load assigned stylometric feature matrices
X_train_stylo = np.load(
    "data/processed/X_train_stylo.npy"
)

X_val_stylo = np.load(
    "data/processed/X_val_stylo.npy"
)

X_test_stylo = np.load(
    "data/processed/X_test_stylo.npy"
)


# Load TF-IDF matrices
X_train_tfidf = sparse.load_npz(
    "data/processed/X_train_tfidf.npz"
)

X_val_tfidf = sparse.load_npz(
    "data/processed/X_val_tfidf.npz"
)

X_test_tfidf = sparse.load_npz(
    "data/processed/X_test_tfidf.npz"
)


# ------------------------------------------------------------
# 4.2 Combine TF-IDF and Assigned Features
# ------------------------------------------------------------

X_train = sparse.hstack([
    X_train_tfidf,
    sparse.csr_matrix(X_train_stylo)
]).tocsr()


X_val = sparse.hstack([
    X_val_tfidf,
    sparse.csr_matrix(X_val_stylo)
]).tocsr()


X_test = sparse.hstack([
    X_test_tfidf,
    sparse.csr_matrix(X_test_stylo)
]).tocsr()


print(
    "Combined feature matrix shapes:"
)

print(
    X_train.shape,
    X_val.shape,
    X_test.shape
)


# ------------------------------------------------------------
# 4.3 Baseline Model: Logistic Regression
# ------------------------------------------------------------

baseline_lr = LogisticRegression(
    max_iter=1000,
    C=1.0,
    random_state=42
)

baseline_lr.fit(
    X_train,
    y_train
)


val_lr_probs = (
    baseline_lr.predict_proba(X_val)[:, 1]
)

val_lr_preds = (
    val_lr_probs >= 0.5
).astype(int)


print(
    "Logistic Regression (Baseline) "
    f"Validation ROC-AUC: "
    f"{roc_auc_score(y_val, val_lr_probs):.4f}"
)

print(
    "Logistic Regression (Baseline) "
    f"Validation F1: "
    f"{f1_score(y_val, val_lr_preds):.4f}"
)


# ------------------------------------------------------------
# 4.4 Calibrated Linear SVM
#     Select C using Validation ROC-AUC
# ------------------------------------------------------------

best_c = 1.0
best_svm_auc = -1.0
best_svm = None

for c_val in [0.1, 0.5, 1.0, 2.0]:

    base_svc = LinearSVC(
        C=c_val,
        random_state=42,
        max_iter=3000
    )

    clf_svm = CalibratedClassifierCV(
        base_svc,
        cv=3
    )

    clf_svm.fit(
        X_train,
        y_train
    )

    val_probs = (
        clf_svm.predict_proba(X_val)[:, 1]
    )

    auc = roc_auc_score(
        y_val,
        val_probs
    )

    print(
        f"SVM (C={c_val}) "
        f"Validation ROC-AUC: {auc:.4f}"
    )

    if auc > best_svm_auc:

        best_svm_auc = auc
        best_c = c_val
        best_svm = clf_svm


print(
    f"\nBest SVM: C={best_c} "
    f"(Validation ROC-AUC={best_svm_auc:.4f})"
)


# ------------------------------------------------------------
# 4.5 Random Forest Hyperparameter Tuning
#     Select configuration using Validation ROC-AUC
# ------------------------------------------------------------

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
            random_state=42
        )

        rf.fit(
            X_train,
            y_train
        )

        val_probs = (
            rf.predict_proba(X_val)[:, 1]
        )

        auc = roc_auc_score(
            y_val,
            val_probs
        )

        print(
            f"Random Forest "
            f"(n_estimators={n_est}, max_depth={max_d}) "
            f"Validation ROC-AUC: {auc:.4f}"
        )

        if auc > best_rf_auc:

            best_rf_auc = auc
            best_rf_cfg = (n_est, max_d)
            best_rf = rf


print(
    f"\nBest Random Forest: {best_rf_cfg} "
    f"(Validation ROC-AUC={best_rf_auc:.4f})"
)


# ------------------------------------------------------------
# 4.6 Feedforward Neural Network (MLP)
# ------------------------------------------------------------

mlp_model = MLPClassifier(
    hidden_layer_sizes=(256, 64),
    activation="relu",
    alpha=1e-4,
    batch_size=64,
    learning_rate_init=1e-3,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=5,
    random_state=42
)

mlp_model.fit(
    X_train,
    y_train
)


val_mlp_probs = (
    mlp_model.predict_proba(X_val)[:, 1]
)

val_mlp_preds = (
    val_mlp_probs >= 0.5
).astype(int)


print(
    "Feedforward NN (MLP) "
    f"Validation ROC-AUC: "
    f"{roc_auc_score(y_val, val_mlp_probs):.4f}"
)

print(
    "Feedforward NN (MLP) "
    f"Validation F1: "
    f"{f1_score(y_val, val_mlp_preds):.4f}"
)


# ------------------------------------------------------------
# 4.7 Final Evaluation on Held-Out Test Set
# ------------------------------------------------------------

models = {
    "Logistic Regression (Baseline)": baseline_lr,
    f"SVM (C={best_c})": best_svm,
    f"Random Forest (est={best_rf_cfg[0]}, d={best_rf_cfg[1]})": best_rf,
    "Feedforward NN (MLP)": mlp_model
}


results_rows = []
test_predictions = {}
test_probabilities = {}


for name, model in models.items():

    probs = (
        model.predict_proba(X_test)[:, 1]
    )

    preds = (
        probs >= 0.5
    ).astype(int)


    test_predictions[name] = preds
    test_probabilities[name] = probs


    results_rows.append({

        "Model": name,

        "Accuracy": accuracy_score(
            y_test,
            preds
        ),

        "Precision": precision_score(
            y_test,
            preds,
            zero_division=0
        ),

        "Recall": recall_score(
            y_test,
            preds,
            zero_division=0
        ),

        "F1-Score": f1_score(
            y_test,
            preds,
            zero_division=0
        ),

        "ROC-AUC": roc_auc_score(
            y_test,
            probs
        )
    })


    # Save trained model
    safe_name = (
        name.lower()
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("=", "")
        .replace(",", "")
    )

    joblib.dump(
        model,
        f"models/{safe_name}.joblib"
    )


# Create and save metrics table
metrics_df = (
    pd.DataFrame(results_rows)
    .sort_values(
        by="F1-Score",
        ascending=False
    )
    .reset_index(drop=True)
)


print("\n=== Test Set Metrics ===")

print(
    metrics_df.round(4).to_string(index=False)
)


metrics_df.to_csv(
    "reports/metrics/phase4_test_metrics.csv",
    index=False
)


# ------------------------------------------------------------
# 4.8 Confusion Matrices
# ------------------------------------------------------------

fig, axes = plt.subplots(
    2, 2,
    figsize=(13, 10)
)

axes = axes.flatten()


for idx, (name, preds) in enumerate(
    test_predictions.items()
):

    cm = confusion_matrix(
        y_test,
        preds
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[
            "Pred Human (0)",
            "Pred AI (1)"
        ],
        yticklabels=[
            "True Human (0)",
            "True AI (1)"
        ],
        ax=axes[idx]
    )

    axes[idx].set_title(
        f"Confusion Matrix — {name}"
    )


plt.tight_layout()

plt.savefig(
    "reports/figures/phase4_confusion_matrices.png",
    dpi=300
)

plt.close()


# ------------------------------------------------------------
# 4.9 Error Analysis for the Highest-F1 Model
# ------------------------------------------------------------

best_model_name = metrics_df.loc[0, "Model"]

best_preds = test_predictions[
    best_model_name
]

best_probs = test_probabilities[
    best_model_name
]


eval_df = test_df.copy()

eval_df["pred_target"] = best_preds

eval_df["pred_prob_ai"] = best_probs


eval_df["error_type"] = np.where(

    (eval_df["target"] == 0)
    & (eval_df["pred_target"] == 1),

    "False Positive (Human -> AI)",

    np.where(

        (eval_df["target"] == 1)
        & (eval_df["pred_target"] == 0),

        "False Negative (AI -> Human)",

        "Correct"
    )
)


errors_df = eval_df[
    eval_df["error_type"] != "Correct"
].copy()


print(
    f"Best Model: {best_model_name}"
)

print(
    f"Total Test Samples: {len(eval_df)} "
    f"| Errors: {len(errors_df)} "
    f"({len(errors_df) / len(eval_df) * 100:.2f}%)"
)


print(
    errors_df["error_type"].value_counts()
)


# False Negatives by AI generator
if "model_source" in errors_df.columns:

    fn_df = errors_df[
        errors_df["error_type"]
        == "False Negative (AI -> Human)"
    ]

    if len(fn_df) > 0:

        print(
            "\nFalse Negatives by AI Model Source:"
        )

        print(
            fn_df["model_source"].value_counts()
        )


# Mean feature values by error type
stylo_summary_cols = [
    "f10_avg_word_length",
    "f32_double_quotes_count",
    "f54_foreign_letters_count",
    "f76_passive_voice_sentences",
    "f98_bert_cls_log10"
]


print(
    "\nMean Stylometric Features by Error Type:"
)

print(
    eval_df.groupby("error_type")[
        stylo_summary_cols
    ].mean().round(4)
)


# Display five most confident errors
top_errors = (
    errors_df.assign(
        confidence_err=np.where(
            errors_df["pred_target"] == 1,
            errors_df["pred_prob_ai"],
            1 - errors_df["pred_prob_ai"]
        )
    )
    .sort_values(
        by="confidence_err",
        ascending=False
    )
    .head(5)
)


for _, row in top_errors.iterrows():

    print("-" * 60)

    print(
        f"Type: {row['error_type']} "
        f"| Model Source: {row.get('model_source', 'N/A')} "
        f"| Prob(AI): {row['pred_prob_ai']:.3f}"
    )

    print(
        f"Snippet: {str(row['raw_text'])[:200]}..."
    )


# Save error analysis
errors_df.to_csv(
    "reports/metrics/phase4_error_analysis.csv",
    index=False
)


print("\nPhase 4 completed successfully.")
