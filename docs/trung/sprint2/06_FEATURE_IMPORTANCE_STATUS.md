# S2-T07 — Feature importance

**BLOCKED_BY_MODEL_HANDOFF.** Request from Tú: trained E4–E6 pipelines, preprocessing column/one-hot mapping, model/version/hash, training split hash/seed, validation inputs with transaction IDs, model metadata and approved serialization. From Khoa: validation-only evaluation protocol, metric and uncertainty/repetition policy.

After delivery, examine LR standardized coefficients with encoded feature mapping, RF impurity importance (interpret high-cardinality bias), LGBM gain and split counts, and permutation importance on validation only with fixed seed/repeats and metric (e.g. average precision). Aggregate carefully to four behavioral groups and retain all constituent results. Correlation is not model importance, importance is not causal, and validation contribution is not evidence from test. Do not use test for selection.


## Final compatibility update

Post-fix update: BLOCKED_BY_MODEL_HANDOFF remains; no fitted E4–E6 models or predictions were supplied.
