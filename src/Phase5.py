# ============================================================
# PHASE 5: SVM FEATURE INTERPRETABILITY
# ============================================================

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import plotly.graph_objects as go

from pathlib import Path
from plotly.subplots import make_subplots


Path("reports/metrics").mkdir(
    parents=True,
    exist_ok=True
)

Path("reports/figures").mkdir(
    parents=True,
    exist_ok=True
)


# ------------------------------------------------------------
# 5.1 Load Test Metrics, Selected SVM and TF-IDF Vectorizer
# ------------------------------------------------------------

metrics_df = pd.read_csv(
    "reports/metrics/phase4_test_metrics.csv"
)

svm_row = metrics_df[
    metrics_df["Model"].str.startswith("SVM (")
]

if svm_row.empty:

    raise RuntimeError(
        "No SVM model was found in the metrics file."
    )


svm_name = svm_row.iloc[0]["Model"]


safe_name = (
    svm_name.lower()
    .replace(" ", "_")
    .replace("(", "")
    .replace(")", "")
    .replace("=", "")
    .replace(",", "")
)


best_svm = joblib.load(
    f"models/{safe_name}.joblib"
)


tfidf = joblib.load(
    "models/tfidf_vectorizer.joblib"
)


# ------------------------------------------------------------
# 5.2 Extract Mean SVM Coefficients
# ------------------------------------------------------------

mean_coef = np.mean(

    [
        est.estimator.coef_.ravel()

        for est in best_svm.calibrated_classifiers_
    ],

    axis=0
)


# ------------------------------------------------------------
# 5.3 Create Feature Names
# ------------------------------------------------------------

feature_names = (
    list(tfidf.get_feature_names_out())
    +
    [
        "stylo: f10_avg_word_length",
        "stylo: f32_double_quotes_count",
        "stylo: f54_foreign_letters_count",
        "stylo: f76_passive_voice_sentences",
        "stylo: f98_bert_cls_prob"
    ]
)


# Verify number of features and coefficients
if len(feature_names) != len(mean_coef):

    raise ValueError(
        f"Feature-name count ({len(feature_names)}) "
        f"does not match coefficient count ({len(mean_coef)})."
    )


# ------------------------------------------------------------
# 5.4 Create Coefficient DataFrame
# ------------------------------------------------------------

coef_df = pd.DataFrame({

    "feature": feature_names,

    "coef": mean_coef,

    "abs_coef": np.abs(mean_coef)

})


coef_df = (
    coef_df
    .sort_values(
        by="abs_coef",
        ascending=False
    )
    .reset_index(drop=True)
)


coef_df.to_csv(
    "reports/metrics/phase5_svm_feature_coefficients.csv",
    index=False
)


# ------------------------------------------------------------
# 5.5 Identify Features Indicative of AI and Human
# ------------------------------------------------------------

top_ai = (

    coef_df
    .sort_values(
        by="coef",
        ascending=False
    )
    .head(15)
    .iloc[::-1]
    .reset_index(drop=True)

)


top_hu = (

    coef_df
    .sort_values(
        by="coef",
        ascending=True
    )
    .head(15)
    .iloc[::-1]
    .reset_index(drop=True)

)


# ------------------------------------------------------------
# 5.6 Interactive Plotly Visualization
# ------------------------------------------------------------

fig_p = make_subplots(

    rows=1,
    cols=2,

    subplot_titles=(

        "Top 15 Features Indicative of AI Text (+)",

        "Top 15 Features Indicative of Human Text (-)"

    ),

    horizontal_spacing=0.18

)


fig_p.add_trace(

    go.Bar(
        x=top_ai["coef"],
        y=top_ai["feature"],
        orientation="h",
        marker_color="#d95f02"
    ),

    row=1,
    col=1

)


fig_p.add_trace(

    go.Bar(
        x=top_hu["coef"],
        y=top_hu["feature"],
        orientation="h",
        marker_color="#2b5c8f"
    ),

    row=1,
    col=2

)


fig_p.update_layout(
    height=620,
    width=1250,
    showlegend=False
)

fig_p.show()


# ------------------------------------------------------------
# 5.7 Save PNG Visualization
# ------------------------------------------------------------

ai_codes = [
    f"AI_{i+1:02d}"
    for i in range(len(top_ai))
]

hu_codes = [
    f"HU_{i+1:02d}"
    for i in range(len(top_hu))
]


fig_m, axes = plt.subplots(
    1,
    2,
    figsize=(15, 6.5)
)


# AI-related features
axes[0].barh(
    ai_codes,
    top_ai["coef"],
    color="#d95f02"
)

axes[0].set_title(
    "Top 15 Features Indicative of AI Text (+)"
)

axes[0].set_xlabel(
    "Mean SVM Coefficient"
)

axes[0].grid(
    axis="x",
    linestyle="--",
    alpha=0.5
)


# Human-related features
axes[1].barh(
    hu_codes,
    top_hu["coef"],
    color="#2b5c8f"
)

axes[1].set_title(
    "Top 15 Features Indicative of Human Text (-)"
)

axes[1].set_xlabel(
    "Mean SVM Coefficient"
)

axes[1].invert_xaxis()

axes[1].grid(
    axis="x",
    linestyle="--",
    alpha=0.5
)


plt.tight_layout()


plt.savefig(
    "reports/figures/phase5_svm_top_features.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig_m)


# ------------------------------------------------------------
# 5.8 Display Top AI and Human Features
# ------------------------------------------------------------

print("=== Top AI Features Reference ===")

print(
    pd.DataFrame({
        "code": ai_codes,
        "feature": top_ai["feature"],
        "coef": top_ai["coef"].round(4)
    }).to_string(index=False)
)


print("\n=== Top Human Features Reference ===")

print(
    pd.DataFrame({
        "code": hu_codes,
        "feature": top_hu["feature"],
        "coef": top_hu["coef"].round(4)
    }).to_string(index=False)
)


print(
    "\nPhase 5 completed successfully."
)
