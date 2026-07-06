# Regression Metrics
 
Regression metrics measure the gap between the true value `yᵢ` and the predicted value `ŷᵢ` (read "y-hat"), across N samples. Where they differ is *how* they treat that gap: absolute vs. squared, scale-dependent vs. relative, and so on.

--- 

## Quick Reference: Which Metric When?
 
| Situation | Prefer |
|---|---|
| Want error in original, interpretable units | MAE or RMSE |
| Outliers should be penalized heavily | MSE / RMSE |
| Outliers should NOT dominate the score | MAE |
| Want a normalized "goodness of fit" score | R² |
 
---
 
## A Mental Model to Tie It Together
 
Think of it as two independent choices:
 
1. **How do you punish an error?**
   - Absolute value (MAE) → linear punishment
   - Squared (MSE/RMSE) → punishes big errors disproportionately more
2. **What do you compare the error to?**
   - Nothing, just report the raw error (MAE, MSE, RMSE)
   - A "dumb baseline" of just predicting the mean (R²)