# Classification Metrics
 
All classification metrics are built from the **confusion matrix**:
 
|                     | Predicted Positive | Predicted Negative |
|---------------------|:-------------------:|:-------------------:|
| **Actual Positive** | True Positive (TP)  | False Negative (FN) |
| **Actual Negative** | False Positive (FP) | True Negative (TN)  |
 
Keep this table in mind — almost every metric below is just a different way of combining TP, FP, TN, FN.
 
---

## 5. Specificity (True Negative Rate)
 
**What it measures:** of everything that's actually negative, how much did the model correctly identify as negative. The "recall" of the negative class.
 
**Formula:**
```
Specificity = TN / (TN + FP)
```
 
**Use when:** correctly identifying negatives matters just as much as positives (e.g., confirming a healthy patient is truly healthy).
 
---
