# Classification Metrics
 
All classification metrics are built from the **confusion matrix**:
 
|                     | Predicted Positive | Predicted Negative |
|---------------------|:-------------------:|:-------------------:|
| **Actual Positive** | True Positive (TP)  | False Negative (FN) |
| **Actual Negative** | False Positive (FP) | True Negative (TN)  |
 
Keep this table in mind — almost every metric below is just a different way of combining TP, FP, TN, FN.
 
---

## 3. Recall (a.k.a. Sensitivity, True Positive Rate)
 
**What it measures:** of everything that *actually is* positive, how much did the model catch. It answers "how much am I missing?"
 
**Formula:**
```
Recall = TP / (TP + FN)
```
 
**Intuition:** high recall = few missed cases.
 
**Use when:** false negatives are costly. Example: cancer detection — you don't want to miss a sick patient.
 
**Precision vs. Recall trade-off:** raising the classification threshold usually increases precision but decreases recall, and vice versa. This is why they're often reported together.
 
---
