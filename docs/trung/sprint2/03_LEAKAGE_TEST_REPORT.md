# S2-T04 — Leakage regression

`python -m pytest tests/test_sprint2_trung.py tests/test_behavioral_features.py -q -rs`: 11 PASS. New synthetic test changes future amount and future merchant/category, deletes future rows, flips labels and compares all ten columns keyed by `trans_num`; existing tests cover adding future records, card isolation, same timestamps, row-order permutation, boundary windows, cold start and cross-split history. No data labels enter behavioral state. New integration smoke runs LR using the existing train-only preprocessing API and verifies keyed score linkage.

A main-branch synthetic integration test independently fails under current pandas 3.1.1 because parsed `datetime64[us]` does not satisfy behavioral input contract `datetime64[ns]`. It predates Sprint 2 changes; the contract is strict and the upstream caller should explicitly cast after parsing. Do not weaken assertions or change temporal formulas.


## Final compatibility update

Post-fix update: focused migration, behavioral and synthetic integration suite 27 PASS, including prior 12 feature tests; full regression 191 PASS. No formula changed.
