# Classification Metrics
 
All classification metrics are built from the **confusion matrix**:
 
|                     | Predicted Positive | Predicted Negative |
|---------------------|:-------------------:|:-------------------:|
| **Actual Positive** | True Positive (TP)  | False Negative (FN) |
| **Actual Negative** | False Positive (FP) | True Negative (TN)  |
 
Keep this table in mind — almost every metric below is just a different way of combining TP, FP, TN, FN.
 
---

## 7. PR-AUC (Precision-Recall AUC)
 
**What it measures:** same idea as ROC-AUC, but plots Precision vs. Recall instead of TPR vs. FPR.
 
**Use when:** your dataset is heavily imbalanced. ROC-AUC can look overly optimistic on imbalanced data because FPR stays low even with many false positives (since TN is huge). PR-AUC focuses only on the positive class and is more honest in these cases.
 
---
 
## 8. Log Loss (Cross-Entropy Loss)
 
**What it measures:** how well the model's *predicted probabilities* match the true labels — not just whether it got the class right, but how confident and correct it was.
 
**Formula (binary case):**
```
Log Loss = -(1/N) × Σ [ yᵢ × log(pᵢ) + (1 - yᵢ) × log(1 - pᵢ) ]
```
where `yᵢ` is the true label (0 or 1), `pᵢ` is the predicted probability of class 1, and N is the number of samples.
 
**Intuition:** it heavily penalizes confident wrong predictions. Predicting 0.99 for something that's actually 0 hurts a lot more than predicting 0.51.
 
**Use when:** you care about calibrated probabilities, not just correct labels (e.g., risk scoring).
 
---
 
## 9. Matthews Correlation Coefficient (MCC)
 
**What it measures:** a balanced measure that uses all four confusion matrix values at once, treated symmetrically. Considered one of the most reliable single-number metrics for imbalanced binary classification.
 
**Formula:**
```
MCC = (TP×TN - FP×FN) / √[(TP+FP)(TP+FN)(TN+FP)(TN+FN)]
```
 
**Interpretation:**
- +1 → perfect prediction
- 0 → no better than random
- -1 → total disagreement between prediction and reality
---
 
