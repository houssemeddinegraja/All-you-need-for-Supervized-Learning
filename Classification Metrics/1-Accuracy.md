# Classification Metrics
 
All classification metrics are built from the **confusion matrix**:
 
|                     | Predicted Positive | Predicted Negative |
|---------------------|:-------------------:|:-------------------:|
| **Actual Positive** | True Positive (TP)  | False Negative (FN) |
| **Actual Negative** | False Positive (FP) | True Negative (TN)  |
 
Keep this table in mind — almost every metric below is just a different way of combining TP, FP, TN, FN.
 
---

## 1. Accuracy
 
**What it measures:** the overall proportion of predictions the model got right.
 
**Formula:**
```
Accuracy = (TP + TN) / (TP + TN + FP + FN)
```
 
**Intuition:** "Out of everything I predicted, how much did I get right?"
 
**Watch out for:** imbalanced datasets. If 95% of emails are "not spam," a model that always predicts "not spam" gets 95% accuracy while being useless. In that case, prefer Precision/Recall/F1.
 
---
