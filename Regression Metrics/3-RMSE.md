# Regression Metrics
 
Regression metrics measure the gap between the true value `yᵢ` and the predicted value `ŷᵢ` (read "y-hat"), across N samples. Where they differ is *how* they treat that gap: absolute vs. squared, scale-dependent vs. relative, and so on.

--- 

## 3. Root Mean Squared Error (RMSE)
 
**What it measures:** the same thing as MSE, but brought back to the original units by taking the square root.
 
**Formula:**
```
RMSE = √MSE = √[ (1/N) × Σ (yᵢ - ŷᵢ)² ]
```
 
**Intuition:** like MAE, it's interpretable in the original units, but it still penalizes large errors more heavily because of the squaring step before the square root.
 
**MAE vs. RMSE:** RMSE ≥ MAE always. The bigger the gap between them, the more the errors vary in size (i.e., a few large errors mixed with many small ones). If MAE ≈ RMSE, errors are fairly uniform in size.
 
---
