# Regression Metrics
 
Regression metrics measure the gap between the true value `yᵢ` and the predicted value `ŷᵢ` (read "y-hat"), across N samples. Where they differ is *how* they treat that gap: absolute vs. squared, scale-dependent vs. relative, and so on.

---

## 2. Mean Squared Error (MSE)
 
**What it measures:** the average of the *squared* errors.
 
**Formula:**
```
MSE = (1/N) × Σ (yᵢ - ŷᵢ)²
```
 
**Intuition:** squaring makes large errors count much more than small ones. An error of 10 contributes 100; an error of 20 contributes 400 — four times as much, not twice.
 
**Properties:**
- Sensitive to outliers (this can be good or bad depending on your goal).
- Not in the same units as the target (it's in "squared dollars," for example), which makes it harder to interpret directly — this is why RMSE (below) is often preferred for reporting.
---
