## Quick Reference: Which Metric When?
 
| Situation | Prefer |
|---|---|
| Balanced classes, general performance | Accuracy |
| False positives are costly | Precision |
| False negatives are costly | Recall |
| Need one balanced number | F1 |
| Ranking/threshold-independent evaluation | ROC-AUC |
| Highly imbalanced data | PR-AUC, MCC |
| Care about probability confidence | Log Loss |
 
---
 
## Multi-Class Note
 
For more than two classes, Precision, Recall, and F1 are computed **per class** and then aggregated:
- **Macro-average:** compute the metric per class, then take the unweighted mean (treats all classes equally).
- **Weighted-average:** same, but weighted by number of true instances per class (accounts for imbalance).
- **Micro-average:** aggregate TP/FP/FN across all classes first, then compute the metric (dominated by frequent classes).
