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
 
![ROC Curve and AUC](roc_curve.png)
 
**How to read this plot:**
- **Blue curve** — the model's ROC curve. Each point on it corresponds to a different classification threshold. As the threshold is lowered from 1 → 0, the model flags more things as positive, so both TPR and FPR climb, tracing this path from (0,0) to (1,1).
- **Shaded blue area** — this *is* the AUC. The bigger the area under the blue curve, the better the model separates the two classes.
- **Gray dashed diagonal** — the "no skill" baseline. A model that guesses randomly lands on this line, giving AUC = 0.5. Any real model should sit above it.
- **Green dotted corner** — the curve of a hypothetical perfect classifier: it reaches TPR = 1 while FPR is still 0, giving AUC = 1.0.
- **Red dot** — one specific threshold (0.5) picked out on the curve, showing the exact TPR/FPR pair the model achieves at that cutoff. Moving this point up the curve (lower threshold) trades more false positives for more true positives caught.
**Key takeaway:** the curve's *shape* tells you the whole precision/recall trade-off story at once, and the AUC number condenses that whole shape into a single "how good is this model at separating the classes, regardless of threshold" score.
 
---
