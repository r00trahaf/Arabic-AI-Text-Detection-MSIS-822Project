# Phase 4 Report: Modeling, Evaluation & Error Analysis (`MSIS-822`)

## 1. Overview & Experimental Setup

Phase 4 focused on training, evaluating, and diagnosing classification models to distinguish between human-written (`0`) and AI-generated (`1`) Arabic academic abstracts using the `KFUPM-JRCAI/arabic-generated-abstracts` dataset.

To maintain strict methodological integrity and prevent data leakage, the dataset was split by `source_id` into:
- **Training set:** `70%` (`9,005` samples)
- **Validation set:** `15%` (`1,930` samples)
- **Test set:** `15%` (`1,935` samples)

Feature representations combined `5,000` `TF-IDF` features (`1–2` n-grams) with `5` stylometric and AraBERT-derived features (`aubmindlab/bert-base-arabertv02`), including `f98_bert_cls_log10`. All models were evaluated on the held-out test set at the default `0.50` decision threshold.

---

## 2. Test Set Evaluation Results

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SVM (`C=0.5`)** | **0.9597** | **0.9823** | 0.9671 | **0.9746** | 0.9878 |
| **Feedforward NN (`MLP`)** | **0.9597** | **0.9823** | 0.9671 | **0.9746** | **0.9893** |
| **Logistic Regression** | 0.9463 | 0.9593 | 0.9742 | 0.9667 | 0.9835 |
| **Random Forest (`300`, `None`)** | 0.9178 | 0.9191 | **0.9839** | 0.9504 | 0.9836 |

### Key Takeaways
- **`SVM (C=0.5)`** and **`MLP`** tied for the strongest overall performance with `0.9597` accuracy and `0.9746` F1-score, while **`MLP`** achieved a slightly higher `ROC-AUC` (`0.9893` vs. `0.9878`).
- **`Logistic Regression`** served as a solid baseline (`0.9667` F1-score, `0.9835` ROC-AUC).
- **`Random Forest (`300`, `None`)`** achieved the highest `Recall` (`0.9839`) but lower `Precision` (`0.9191`) and `Accuracy` (`0.9178`), reflecting sensitivity to high-dimensional sparse features and class balance (`80%` AI).

---

## 3. Error Analysis (`SVM`, `C=0.5`)

At the default `0.50` threshold, **`SVM (C=0.5)`** produced **`78` errors out of `1,935` test samples (`4.03%` error rate)**:

- **By Error Type**
  - **False Negatives (`AI -> Human`):** `51` samples
  - **False Positives (`Human -> AI`):** `27` samples
- **False Negatives by Generator (`model_source`)**
  - **`jais`:** `33` samples
  - **`llama`:** `16` samples
  - **`openai`:** `2` samples
  - **`allam`:** `0` samples in the test set
- **Stylometric Patterns Across Outcomes**
  - **Correct predictions:** mean `f10_avg_word_length` of `5.3907` and mean `f76_passive_voice_sentences` of `1.1896`
  - **False Negatives (`AI -> Human`):** lower mean `f10_avg_word_length` (`4.9970`) and lower mean `f76_passive_voice_sentences` (`0.4706`), suggesting AI-generated abstracts whose structure closely resembled human writing
  - **False Positives (`Human -> AI`):** higher mean `f10_avg_word_length` (`5.4230`), where formal academic style, quotation marks, or compound expressions occasionally produced high AI probability scores (e.g., `0.993`)

---

## 4. Decision Threshold & Summary

The default `0.50` decision threshold was kept unchanged so all models could be evaluated under consistent, unbiased conditions. Phase 4 provides a clear performance benchmark (`F1 = 0.9746`) and actionable error patterns to guide Phase 5 model comparison, feature interpretation, and final reporting.