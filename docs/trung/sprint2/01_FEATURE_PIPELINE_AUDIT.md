# S2-T01 — Feature pipeline audit

`python -m src.features.validate_behavioral` PASS on all 1,852,394 feature rows; expected order, feature dtypes, feature checksums, input hashes, split hash and exact ID coverage pass. Train 1,037,340; validation 259,335; test 555,719. `nearest_row_count`; split hash `aabb7d14153b48bc353dc84d25b624cce1b74f321edb74edfc6138ba08faf5b8`. Behavioral artifacts unchanged; no missing artifacts or regeneration.

**Upstream compatibility blocker:** current split manifest and train/validation/test Parquet encode `trans_num` as Arrow `large_string`, while main's `test_data_integration.py` and `app.cli` require Arrow `string`. Processed `transactions.parquet` has Arrow `string`. The feature validator checks its own outputs but does not enforce upstream split Arrow type; thus its PASS does not supersede this failure. Coordinate with Toàn on artifact regeneration/serialization under approved procedure; do not overwrite Sprint 1 artifacts or change metadata silently. Temporal semantics and row coverage are supported by prior T03 checks and current validator.


## Final compatibility update

Post-fix update: migrated local split schema now matches Arrow string contract; behavioral validator PASS, data-only application validator PASS, split hash and exact IDs pass. See `10_ARROW_ARTIFACT_MIGRATION_REPORT.md` for before/after checksums and provenance.
