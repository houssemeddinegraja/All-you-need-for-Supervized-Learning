# Classification Metrics
 
All classification metrics are built from the **confusion matrix**:
 
|                     | Predicted Positive | Predicted Negative |
|---------------------|:-------------------:|:-------------------:|
| **Actual Positive** | True Positive (TP)  | False Negative (FN) |
| **Actual Negative** | False Positive (FP) | True Negative (TN)  |
 
Keep this table in mind — almost every metric below is just a different way of combining TP, FP, TN, FN.
 
---

## 2. Precision
 
**What it measures:** of everything the model *predicted* as positive, how much was actually positive. It answers "how trustworthy are my positive predictions?"
 
**Formula:**
```
Precision = TP / (TP + FP)
```
 
**Intuition:** high precision = few false alarms.
 
**Use when:** false positives are costly. Example: spam filter — you don't want to mark real emails as spam.
 
---
