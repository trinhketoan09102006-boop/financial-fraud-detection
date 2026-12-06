# Sprint 2 — Local Arrow migration and provenance

## Before and after

Before: manifest `trans_num`/`split` and ten text fields in each of train, validation, test were `large_string`. After: all conforming `string`; 25 normalized fields and feature output order/dtypes verified. Processed Parquet and three behavioral Parquets were not replaced. Column order remains unchanged within every migrated file.

| Artifact | Rows | Before SHA-256 | After SHA-256 |
|---|---:|---|---|
| `split_manifest.parquet` | 1,852,394 | `86d8a6e44e01464a82540ba07ff0a1da8e1a44045c61a94436351f36f987fe96` | `ed8f1fb28f3a292a2acf2a6cd0ad137b2b8241a1959669f3088e3be6c4826913` |
| `train.parquet` | 1,037,340 | `9c816f595a5e0b866a14a3a315c0cee11c68f5c70df63a956f3e22490ebc13ce` | `79993a9f14f787baad36c8aed2a8fd379fc88278ccf45072cfd781ba78fc6be5` |
| `validation.parquet` | 259,335 | `fea4d6277c283d3b82b19fb26604c2c1b4444c6ac165e22a148918c842cd5d8f` | `0808fc76354576738d565d494fd32c769516637678653808792857f02dd86cdb` |
| `test.parquet` | 555,719 | `2cc7727fd2f00f57212d58fc5b12dc912613e0857a9a286cc417c45c0fefb764` | `912733361618137dd3b1ee70bcf765762a70410979d8f0e50434175fedcff4c7` |

Split policy `nearest_row_count`; semantic hash `aabb7d14153b48bc353dc84d25b624cce1b74f321edb74edfc6138ba08faf5b8` before/after. Safe Arrow conversion readback and reverse cast compared every column, every row and null bitmap exactly; all passed. Independent pandas exact value comparisons, non-null unique IDs, split coverage against manifest and behavioral IDs, chronological order and expected counts also passed. Original feature files and values remained unchanged, and their runtime metadata output checksums validate.

## Backup, rollback, metadata

Before replacement, copies of four split files, split metadata and behavioral runtime metadata were saved under `C:/Users/MSI/Documents/Codex/2026-11-22/files-pasted-by-the-user-task/s2_artifact_backup_20261206/`; SHA-256 was checked against originals. Rollback rehearsal copied every backup to an isolated scratch destination and verified byte hashes. Replacement was done from complete validated temporary copies; installer has exception rollback and checksum verification. A machine/process termination between individual file replacements is not an atomic multi-file transaction; if interrupted, restore all files listed in `backup_manifest.json` together before use. The retained installer and migration audit in workspace provide recovery details.

Behavioral runtime metadata records old/new manifest SHA, original metadata SHA, version/environment and an explicit statement that feature outputs were **not regenerated** from migrated inputs; only the manifest binding was updated after logical equivalence and output checksums were validated. Historical Sprint 1 reference remains unchanged. `src.features.validate_behavioral` and application data-only validation pass with migrated artifacts. Existing source raw/processed Parquet and split hash unchanged. Backup remains retained; do not delete without user approval.

Migration performed with Python 3.14.4, pandas 3.1.1, PyArrow 26.0.1; Python 3.13/PyArrow 22 compatibility execution not tested.
