# S2-T06 — E4–E6 handoff

`src.features.sprint2_integration.prepare_split(transactions, manifest, features, split)` checks non-null unique IDs, exact manifest/source coverage and feature/split ID coverage, returns `(X,y,ids)` in original transaction order, preserving NaN. X order is seven baseline numeric, ten `src.features.behavioral.FEATURES`, then two categorical, matching Final Demo numeric-plus-categorical contract. The API takes all source rows and full manifest plus the selected feature split.

```python
from src.features.sprint2_integration import prepare_split
from src.features.behavioral import FEATURES
from src.models.preprocessing import load_feature_columns
from src.models.train import train
from src.models.predict import prediction_frame
X, y, ids = prepare_split(transactions, manifest, features, 'train')
num, cat = load_feature_columns()
model, seconds = train({'model_id':'lr', 'seed':42, 'numeric_features':num+FEATURES, 'categorical_features':cat}, X, y)
pred = prediction_frame(model, X, ids, 'lr', 'train')
```

Synthetic LR fit/predict/ID smoke PASS; E4=lr, E5=rf, E6=lgbm under `configs/models/baseline.yaml`, seed 42 and same approved manifest/hash, validate labels and hyperparameters with Tú before experiments. No real E4–E6 experiments were run. Fit preprocessing only on train; compute behavioral features before any sampling. Source `data/processed/transactions.parquet`, manifest `data/splits/split_manifest.parquet`, features `data/features/behavioral_v1/{train,validation,test}.parquet`, metadata JSON alongside. Numeric seven behavioral float64 and three int32 counts; ID Arrow string, preserve NaN. `docs/trung/BEHAVIORAL_V1_ARTIFACT_REFERENCE.json` contains hashes. Split hash `aabb7d14153b48bc353dc84d25b624cce1b74f321edb74edfc6138ba08faf5b8`. Exact byte checks use runtime metadata; cross-version Parquet hashes can differ.

**Historical issue resolved locally:** the earlier split/manifest `large_string` mismatch was migrated and validated. Toàn should review the compatibility changes and provenance. Do not use test labels for model/threshold selection.


## Final compatibility update

Post-fix update: real train and validation `prepare_split` smoke PASS: 1,037,340 and 259,335 rows, 19 columns, original row order, exact feature values and NaNs (4,820 / 95 cells). Synthetic train-only imputer and prediction linkage PASS. Migrated manifest checksum now differs from historical Sprint 1 reference; consult runtime metadata and `10_ARROW_ARTIFACT_MIGRATION_REPORT.md`. Technical E4–E6 handoff READY; actual E4–E6 experiments remain Tú responsibility.

## Operational handoff — reviewed interface

Feature pipeline version `behavioral_v1`. Exact X column order returned by `prepare_split`:

1. `amt` (float64), `hour` (int8), `day_of_week` (int8), `month` (int8), `is_weekend` (int8), `age_at_transaction` (float32), `merchant_distance_km` (float32).
2. `txn_count_1h`, `txn_count_24h`, `txn_count_7d` (int32), `hist_amt_mean`, `hist_amt_std`, `amt_ratio`, `txn_recency`, `is_new_merchant`, `is_new_category`, `hour_deviation` (float64).
3. `merchant`, `category` (Arrow string categorical).

The numeric feature list passed to the preprocessor is the seven baseline numeric fields followed by the ten behavioral fields; categorical list is `[merchant, category]`. X order is seven baseline numeric + ten behavioral numeric + two baseline categorical. `trans_num` is an Arrow string join key, retained separately for prediction linkage; `cc_num`, timestamp, target and metadata are never model features. Three counts have true zero on cold start; historical statistics, ratio, recency and hour deviation remain NaN when undefined. Current production merchant/category are required; do not conflate missing with novelty. Impute/encode/scale only from training data.

Obtain authorized raw inputs or separately verified upstream `data/processed/transactions.parquet` and `data/splits/{split_manifest,train,validation,test}.parquet`, `split_metadata.json`. The feature artifacts are `data/features/behavioral_v1/{train,validation,test}.parquet` plus runtime `metadata.json`. For absent artifacts, follow approved `python -m src.data.pipeline --stage all --cutoff-policy nearest_row_count` and `python -m src.features.behavioral` only after ensuring destination is empty and obtaining data access. Never overwrite existing artifacts without backup. The fixed split hash is `aabb7d14153b48bc353dc84d25b624cce1b74f321edb74edfc6138ba08faf5b8`; train/validation/test sizes 1,037,340 / 259,335 / 555,719.

For mismatched upstream Arrow types, first run `python -m src.data.migrate_arrow_schema` for read-only audit. To generate proposed copies only, use `python -m src.data.migrate_arrow_schema --output <empty-separate-directory>`; this does not install, roll back or update metadata. Review `10_ARROW_ARTIFACT_MIGRATION_REPORT.md`, backup, full logical equality, split hash, behavioral checksums and provenance before any authorized replacement. Physical Parquet hashes can change on schema migration. Original behavioral outputs were not regenerated by this migration.

Before any model fitting:

```powershell
.\.venv-clean\Scripts\python.exe -m src.features.validate_behavioral
.\.venv-clean\Scripts\python.exe -m pytest tests/test_behavioral_features.py tests/test_sprint2_trung.py -q -rs
.\.venv-clean\Scripts\python.exe -c "from app.cli import validate_data_artifacts; print(validate_data_artifacts())"
```

With checked inputs, the code example above is exercised on synthetic fixtures; it uses the existing model API, and a real-data join was validated on full train/validation without training. Preserve the returned `ids` with each score. For E4/E5/E6 use `model_id` `lr`/`rf`/`lgbm`, seed 42 and respective `configs/models/baseline.yaml` settings; no resampling. Ensure preprocessing fits only training X; do not overwrite E1–E3 artifacts or select using test labels.

For subsequent feature importance and cold-start model analysis, Tú should provide fitted model(s), model metadata, feature order and preprocessing pipeline, validation predictions and metrics, seed, config hash, model checksum, experiment ID, split hash, and source commit SHA. This handoff certifies interface readiness, not completion or performance of E4–E6.
