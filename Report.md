# Reading a `classification_report` Output

This is what you get when you print `classification_report(y_test, predictions)` in scikit-learn. It looks dense, but it's really just the metrics from `classification_metrics.md` sliced up **per class**, plus a few summary rows at the bottom.

We'll use your exact output as the running example:

```
=======================================================
Test Accuracy : 0.9500
=======================================================
              precision    recall  f1-score   support
           0       1.00      0.95      0.97       234
           1       0.31      0.83      0.45         6
    accuracy                           0.95       240
   macro avg       0.65      0.89      0.71       240
weighted avg       0.98      0.95      0.96       240
=======================================================
```

---

## 1. The row labels (`0`, `1`) — which class is being scored

**What it measures:** each row treats one class as "the positive class" for that row, and scores the model only on how well it identified *that* class.

- Row `0` → "when the true answer is class 0, how well did the model do?"
- Row `1` → "when the true answer is class 1, how well did the model do?"

**In your table:** you have 2 classes (0 and 1) — this is a binary classification problem, but scikit-learn still gives you a separate report line for each class rather than a single combined number, because performance can be wildly different per class (and in your case, it is).

---

## 2. `support` — how many real examples of that class existed

**What it measures:** the actual number of true instances of that class in your test set. Not a performance score — just a count.

**In your table:** 234 examples were truly class 0, and only 6 were truly class 1, out of 240 total. This is a **heavily imbalanced dataset** (about 97.5% / 2.5%).

**How to know if it's "good" or "bad":** support isn't good or bad by itself, but it's the most important number to check *first* — it tells you how much you should trust the other numbers in that row. A precision/recall/f1 computed from only 6 examples (like row `1`) is far less statistically reliable than one computed from 234.

---

## 3. Precision (per class)

**What it measures:** of everything the model *predicted* as this class, what fraction was actually correct.

**In your table:**
- Class 0: **1.00** → every single time the model predicted class 0, it was right. Perfect precision.
- Class 1: **0.31** → only 31% of the time the model predicted class 1, it was actually right. The other 69% were false alarms.

**How to know if it's good or bad:** closer to 1.00 is better. A precision of 0.31 is generally poor — it means most of the model's "class 1" predictions are wrong. Low precision on a rare class is extremely common: since class 1 is rare, even a small number of misclassified class-0 examples can flood the "predicted class 1" bucket and tank precision.

---

## 4. Recall (per class)

**What it measures:** of everything that is *actually* this class, what fraction did the model correctly catch.

**In your table:**
- Class 0: **0.95** → the model correctly caught 95% of the true class-0 examples (missed 5%).
- Class 1: **0.83** → the model correctly caught 83% of the true class-1 examples (missed 17%, i.e. 1 out of 6).

**How to know if it's good or bad:** closer to 1.00 is better. 0.83 recall on class 1 actually looks decent on paper — but remember, with only 6 examples, that's 5 out of 6 caught. One more miss or catch shifts this number by ~17 percentage points, so don't over-read small differences here.

---

## 5. F1-score (per class)

**What it measures:** the harmonic mean of precision and recall for that class — a single number balancing "few false alarms" against "few missed cases."

**In your table:**
- Class 0: **0.97** → excellent, both precision and recall are high.
- Class 1: **0.45** → poor. Even though recall (0.83) looked okay, the low precision (0.31) drags the F1 down hard, because the harmonic mean punishes imbalance between the two.

**How to know if it's good or bad:** an F1 around 0.45 signals the model isn't reliably usable for that class yet, even if it "catches most of them," because more than half the time it flags class 1 it's wrong.

---

## 6. `accuracy` (the row, not the number at the top)

**What it measures:** overall proportion of correct predictions across *all* classes combined — one single number for the whole model.

**In your table:** 0.95 (matches "Test Accuracy" printed above the table — same number, just repeated inside the report too).

**How to know if it's good or bad — the trap:** 95% sounds great, but it's misleading here. Since 234 out of 240 examples (97.5%) are class 0, a lazy model that *always* predicts class 0 would already score ~97.5% accuracy while catching zero class-1 cases. Your model's 95% accuracy is actually **slightly worse** than that lazy baseline — accuracy alone hides how badly it's doing on the minority class. This is exactly why the per-class rows above matter more than this single number on imbalanced data.

---

## 7. `macro avg` — the unweighted average across classes

**What it measures:** takes precision, recall, and F1 for each class and averages them with **equal weight**, regardless of how many examples each class had.

**Formula (for any metric M):**
```
macro avg (M) = (M_class_0 + M_class_1 + ... + M_class_n) / n_classes
```

**In your table:** macro avg precision = (1.00 + 0.31) / 2 = **0.65**; macro avg recall = (0.95 + 0.83) / 2 = **0.89**; macro avg F1 = (0.97 + 0.45) / 2 = **0.71**.

**How to know if it's good or bad:** macro avg answers "how is the model doing on an average class, treating rare and common classes as equally important?" It's the number to watch when you care about the minority class just as much as the majority one (e.g., fraud detection, rare disease diagnosis). Here, the gap between macro avg F1 (0.71) and the class-0 F1 (0.97) is a big red flag — it's being pulled down hard by the weak class-1 performance.

---

## 8. `weighted avg` — the support-weighted average across classes

**What it measures:** same as macro avg, but each class's contribution is weighted by its `support` (how many examples it actually had).

**Formula (for any metric M):**
```
weighted avg (M) = Σ (M_class_i × support_class_i) / total_support
```

**In your table:** weighted avg precision = (1.00×234 + 0.31×6) / 240 ≈ **0.98**; similarly recall ≈ **0.95**, F1 ≈ **0.96**.

**How to know if it's good or bad:** weighted avg tells you "how is the model doing overall, in proportion to how often each class actually shows up?" Because class 0 dominates the dataset, weighted avg looks almost identical to class 0's own scores — which is exactly the problem. **A high weighted avg can mask a badly-performing minority class**, just like plain accuracy can.

---

## Putting It All Together: How to Read *This Specific* Report

1. **Don't trust accuracy (0.95) or weighted avg alone** — they're inflated by the dominant class-0 examples.
2. **Look at class 1's row directly:** precision 0.31, recall 0.83, F1 0.45, support only 6. The model catches most class-1 cases (good recall) but cries wolf a lot when it does (poor precision) — and the sample size is tiny, so treat these numbers as a rough signal, not a precise measurement.
3. **Macro avg F1 (0.71)** is the most honest single-number summary here, since it doesn't let the majority class hide the minority class's weakness.
4. **Conclusion for this report:** the model is very strong on the majority class and unreliable on the rare class. If the rare class is the one you actually care about (e.g., detecting fraud, disease, defects), this model needs work — more minority-class data, `class_weight='balanced'`, resampling (like SMOTE), or a different threshold/metric to optimize for (e.g., tuning for F1 or recall on class 1 instead of accuracy).

---

## Quick Reference: What to Look at First

| Question you're asking | Look at |
|---|---|
| "Is my dataset imbalanced?" | Compare `support` across classes |
| "How good is the model on the class I care about?" | That class's precision/recall/F1 row |
| "Is the model just gaming the majority class?" | Compare macro avg vs weighted avg vs accuracy — a big gap = yes |
| "One overall health-check number for imbalanced data?" | macro avg F1 |
| "One overall health-check number for balanced data?" | accuracy or weighted avg (they'll be similar) |
