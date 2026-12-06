# S2-T00 — Git and environment

Initial branch `trung/feature-engineering-s1`, initial HEAD `6d13c7866d783796dc87852b44b3aaafde34de88`. Fetched `origin/main` and fast-forwarded local main to `09cb24ce5be1d8cdffdf3ccd52b6cb74ae3aea42`; created `trung/s2-feature-analysis` at that SHA. No commit or push.

Verified 14 local files (test, manifest, 11 EDA files, behavioral metadata) were copied with matching SHA-256 to `C:/Users/MSI/Documents/Codex/2026-11-22/files-pasted-by-the-user-task/sprint1_local_backup_20261206`. Binary patch and staged patch were preserved; staged diff was empty. Selectively stashed only `tests/test_mock_data.py`: `stash@{0}` commit `7fba5a524c72d776aa03118cafabab220028fb60`; do not drop without approval. Raw CSV and Parquet were never stashed or overwritten. Existing raw/manifest/EDA modifications remain in working tree.

Old local mock fix enforced Arrow string and card/transaction values; official main uses `dataframe_to_arrow_table` and tests object/pandas/large-string backends and round-trip. Official `tests/test_mock_data.py`: 5 PASS on Python 3.14.4. The old explicit card/transaction checks are retained in backup for Toàn review; do not auto-apply. Raw train SHA-256 `fd7139200dbfcbed0b6742bbe05a4f1abce532c4fef20918228a651647a3e75d`, test `12d553ab19440c752d2531ee1af44bb64f12cc3d3839f1649f19e81c230545f0`, matching official manifest and LFS pointer. HEAD/main index LFS pointer blobs identical. Git LFS reported LFS and file hashes matching; modified status is not content difference.

Interpreter `.venv-clean`: Python 3.14.4, pandas 3.1.1, PyArrow 26.0.1, NumPy 2.5.5, scikit-learn 1.9.1, LightGBM 4.7.0; `pip check` PASS. Main also has a separate Python 3.13 Windows lock; no environment was changed.
