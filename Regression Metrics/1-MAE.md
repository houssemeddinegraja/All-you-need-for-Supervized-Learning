# Regression Metrics
 
Regression metrics measure the gap between the true value `yᵢ` and the predicted value `ŷᵢ` (read "y-hat"), across N samples. Where they differ is *how* they treat that gap: absolute vs. squared, scale-dependent vs. relative, and so on.
 
---
 
## 1. Mean Absolute Error (MAE)
 
**What it measures:** the average size of the error, ignoring direction (over- or under-prediction).
 
**Formula:**
```
MAE = (1/N) × Σ |yᵢ - ŷᵢ|
```
 
**Intuition:** "On average, how far off is the model, in the original units?" If you're predicting house prices in dollars, MAE is in dollars.
 
**Properties:**
- Robust to outliers — a single huge error doesn't dominate the score.
- Treats all errors proportionally to their size (a 20-unit error is exactly twice as bad as a 10-unit error).
---
