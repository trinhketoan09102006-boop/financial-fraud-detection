# S2-T02/T03 — Train feature analysis

Full per-class table with rows, valid/missing counts and rates, mean, median, sample std, p25/p75/p95/p99, zero/novelty rates: `results/features/sprint2/train_feature_by_class.csv`. Differences: `train_class_differences.csv`. Train normal 1,031,372; fraud 5,968. No validation/test labels are used. Correlation matrices and five plots are in the same directory. Boxplots clip at train P99 for display and hide fliers; artifacts are unchanged.

| Group | Features | Behavioral interpretation / limits |
|---|---|---|
| Frequency | txn_count_1h, txn_count_24h, txn_count_7d, txn_recency | Count and elapsed time describe activity and time since previous observed card event; no causation established. |
| Amount | hist_amt_mean, hist_amt_std, amt_ratio | Past amount level/variability and current-to-past ratio; unknown on cold start; units unspecified. |
| Novelty | is_new_merchant, is_new_category | Valid current value not observed in earlier history; first transaction is novel by construction. |
| Temporal | hour_deviation | Circular difference from past card time of day; source timezone unspecified. |

Fraud-minus-normal median amount ratio 4.501, 7-day count -6, recency -11,674.5 seconds. Differences are descriptive and may be skewed/confounded; no inference about model performance or feature selection. `src.features.sprint2_analysis` reproduces tables and plots only into a new empty output directory and never reads validation/test labels.

## Reproduction output location

The reviewed script accepts an empty alternate output directory so the committed Sprint 2 evidence is not overwritten:

```powershell
.\.venv-clean\Scripts\python.exe -m src.features.sprint2_analysis --output-dir results/features/sprint2_reproduction
```

The destination must not be the repository root or inside `data/`; an existing nonempty directory is refused. It uses the existing validated feature and split artifacts, not test labels. The full analysis was not rerun during final review.
