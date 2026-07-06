# Classification Metrics
 
All classification metrics are built from the **confusion matrix**:
 
|                     | Predicted Positive | Predicted Negative |
|---------------------|:-------------------:|:-------------------:|
| **Actual Positive** | True Positive (TP)  | False Negative (FN) |
| **Actual Negative** | False Positive (FP) | True Negative (TN)  |
 
Keep this table in mind — almost every metric below is just a different way of combining TP, FP, TN, FN.
 
---

## 6. ROC Curve & ROC-AUC
 
**What it measures:** how well the model separates the two classes across *all possible thresholds*, not just one.
 
**How it's built:** plot the True Positive Rate (Recall) against the False Positive Rate at every threshold:
```
False Positive Rate (FPR) = FP / (FP + TN)
```
 
**ROC-AUC** = the Area Under this Curve.
 
**Interpretation:**
- AUC = 1.0 → perfect classifier
- AUC = 0.5 → random guessing
- AUC = 0.0 → predictions are perfectly backwards
**Intuition:** AUC is the probability that a randomly chosen positive example is ranked higher (by the model's score) than a randomly chosen negative example.
 
**Use when:** you want a threshold-independent measure of how well the model ranks/separates classes.
 
---
