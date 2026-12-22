# DP-02 model and Final Demo artifact handoff

This checkout intentionally contains only code, configuration, manifests that do not expose test IDs, and documentation. Model binaries and the fixed Final Demo input/manifest must be delivered through the team's access-controlled artifact store. Do not commit those payloads, transaction IDs, generated predictions, or virtual environments.

## Separate model environments

Create one environment per model from the repository root (Python 3.13):

```powershell
py -3.13 -m venv .venv-e3
.\.venv-e3\Scripts\python.exe -m pip install -r requirements-demo-e3.txt
.\.venv-e3\Scripts\python.exe -m pip check

py -3.13 -m venv .venv-final
.\.venv-final\Scripts\python.exe -m pip install -r requirements-demo-final.txt
.\.venv-final\Scripts\python.exe -m pip check
```

E3 requires scikit-learn 1.8.0; M4/E8 requires 1.9.1 to avoid cross-version pickle warnings. The accepted `.venv-final` lacked `matplotlib`, so its full repository test collection was blocked; `matplotlib==3.10.7` is included in both files for the plotting test modules. The isolated environment files pin direct demo/test dependencies, not every transitive package. Fresh installation and cross-machine execution remain **NOT VERIFIED** while package-index access is unavailable.

## Protected payloads and restore paths

Ask the artifact owner for the versioned bundle and verify its published bundle checksum before extracting. Restore these exact relative paths from the repository root:

| Purpose | Restore path | SHA-256 |
|---|---|---|
| Development E3 model | `artifacts/models/development_reproduction/e3/lgbm.joblib` | `5dc46daeb1e447182ac8926322677dad4d2a05029c05314ee37a7dc04179ffbf` |
| Development E3 threshold | `results/sprint2/development/e3_reproduction/threshold.json` | `cb9db5f584b4eda9b02d89ae5c5b5679b9b176dda1e95a8eecb450906ca5c87f` |
| Development E3 metadata | `data/processed/.sprint1_finalization/baseline/run_metadata.json` | `fbdb86c669df1c68e9a7f26204d06488c126c20ea82ba87210f056b2854ddc60` |
| M4/E8 model | `artifacts/models/final/M4_E8/M4.joblib` | `fd70d15cb96605c0434bc17ea58d64fabe501d1419634d4a7503d83627fb7b4f` |
| M4/E8 metadata | `artifacts/models/final/M4_E8/model_metadata.json` | `289bafa9ac12db7c053965e3e33ec6b6b837179e9c7a02bdb46adfa6cac98271` |
| M4/E8 feature config | `artifacts/models/final/M4_E8/behavioral.yaml` | `27a8e632174a1575223d6e1c72739a5138bbfbc1e626ec8383206d13325ef1f2` |
| M4/E8 threshold | `artifacts/models/final/M4_E8/threshold.json` | `1367eb7236207714e338ac11e2e132750d2f376d65ee75ef2198fe1a32f5fbf2` |
| Remaining M4/E8 bundle files | `artifacts/models/final/M4_E8/` | verify every payload against that directory's `SHA256SUMS.txt` |
| Final Demo input | `data/processed/final_demo_protocol_v1/input.parquet` | `76ac0961d19f8c76ca3db7f6befaacfac4a637ba2d33ecdc4286a0ecdcedb66a` |
| Final Demo manifest | `data/samples/final_demo_protocol_v1_manifest.csv` | `110a454b72b53ebacbf0ccc7e0c4e51a9250cac07e81602a0276e33fa74bd089` |

The manifest has 200 test transaction IDs and is deliberately ignored by Git. The input contains those 200 rows and 19 configured behavioral features; it is not the full test partition. The M4/E8 bundle includes model metadata, feature config, threshold, source records, and `SHA256SUMS.txt`. The publisher should provide a SHA-256 for the outer bundle separately, because the checked-in repository has no archive digest for the final distribution package.

After authorized extraction, verify the payloads before launching either model:

```powershell
Get-FileHash -Algorithm SHA256 artifacts/models/development_reproduction/e3/lgbm.joblib
Get-FileHash -Algorithm SHA256 results/sprint2/development/e3_reproduction/threshold.json
Get-FileHash -Algorithm SHA256 data/processed/.sprint1_finalization/baseline/run_metadata.json
Get-FileHash -Algorithm SHA256 artifacts/models/final/M4_E8/M4.joblib
Get-FileHash -Algorithm SHA256 data/processed/final_demo_protocol_v1/input.parquet
Get-FileHash -Algorithm SHA256 data/samples/final_demo_protocol_v1_manifest.csv
```

Then run `python -m app.cli validate` in `.venv-e3` or `python -m app.cli validate --mode final` in `.venv-final`. Run the final CLI command only under the approved Protocol v1.0 and do not regenerate the frozen sample, manifest, feature values, or threshold. Streamlit starts with `python -m streamlit run app/streamlit_app.py` from the selected environment.

## Test and evidence status for handoff

- Historical Development manual E2E: 33/33 PASS in the dated E2E report. Those 33 browser actions were not replayed as a full scripted suite during Final acceptance; see `DP02_FINAL_ACCEPTANCE_REPORT.md`.
- Current full regression in the global environment: 285 passed, 0 failed, 0 skipped.
- Current `.venv-final` DP-02 targeted tests: 92 passed. Full-suite collection remained blocked by `matplotlib` missing at test time; package-index access failed, so no install was performed.
- Screenshots and browser JSON are local historical evidence, not proposed commit content. Some depict the pre-activation locked screen, and others show synthetic transaction-level rows. Keep them out of the PR unless a specific image is separately reviewed and approved for sharing.
