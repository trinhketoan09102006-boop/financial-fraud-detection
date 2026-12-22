# DP-02 Final Model Environment Verification

**Environment:** repository-local `.venv-final`, Python 3.13.7 on Windows. The existing global Python was not changed.

**Snapshot note:** This report documents pre-approval environment checks before the 200-row Final inference. Current accepted CLI and Playwright results are in [DP02_FINAL_ACCEPTANCE_REPORT.md](DP02_FINAL_ACCEPTANCE_REPORT.md).

## Package compatibility and setup

M4/E8 handoff pins installed in `.venv-final`:

| Package | Version | Handoff | Result |
|---|---:|---:|---|
| numpy | 2.5.5 | 2.5.5 | match |
| pandas | 3.1.2 | 3.1.2 | match |
| pyarrow | 26.0.1 | 26.0.1 | match |
| scikit-learn | 1.9.1 | 1.9.1 | match |
| lightgbm | 4.7.0 | 4.7.0 | match |
| imbalanced-learn | 0.14.2 | 0.14.2 | match |
| joblib | 1.6.0 | 1.6.0 | match |

Runtime support installed: Streamlit 1.68.0, Altair 6.0.0, PyYAML 6.0.3 and SciPy 1.18.1 (resolved dependency). Streamlit 1.52.2 was rejected by pip because it requires `pandas<3`; Streamlit 1.68.0 resolves with the handoff-pinned pandas 3.1.2. Pip package resolution and installation succeeded. `.venv-final` has no system-site-packages enabled.

Commands used:

```powershell
py -3.13 -m venv .venv-final
.\.venv-final\Scripts\python.exe -m pip install numpy==2.5.5 pandas==3.1.2 pyarrow==26.0.1 scikit-learn==1.9.1 lightgbm==4.7.0 imbalanced-learn==0.14.2 joblib==1.6.0 PyYAML==6.0.3 streamlit==1.68.0 altair==6.0.0
.\.venv-final\Scripts\python.exe -m pip check
.\.venv-final\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

`pip check`: **No broken requirements found**.

## M4/E8 verification

- Model file SHA-256 matched the handoff/config: `fd70d15cb96605c0434bc17ea58d64fabe501d1419634d4a7503d83627fb7b4f`.
- Loaded with joblib under scikit-learn 1.9.1. Captured warnings included **0 `InconsistentVersionWarning`**.
- `feature_names_in_` exactly matched the 19 configured E8 features and order.
- Existing `predict_score()` ran on one synthetic, explicitly non-holdout row with all 19 fields and returned one finite score: **PASS**.
- No inference was run on the Protocol v1.0 200 test rows. Final Mode was not unlocked.

## Development E3 compatibility

`.venv-final` ran `python -m app.cli validate`: **PASS**. It ran `python -m app.cli demo --config configs/demo.yaml`: **PASS**, 20/20 predictions from the existing synthetic Development sample. Streamlit `AppTest` visited Transaction Analysis, Batch Detection, Demo Scenarios, Model Information and Overview with zero app exceptions, then selected Final and confirmed `FINAL MODE LOCKED`. No Final test rows were inferred.

The E3 artifact was serialized under scikit-learn 1.8.0. It loads and predicts under 1.9.1, but sklearn reports `InconsistentVersionWarning` for its fitted pipeline components. This is a real version mismatch even though the CLI validation/demo succeeded. A single environment cannot be warning-free for both E3 (1.8.0 artifact) and M4/E8 (1.9.1 artifact). Suggested operating choice: keep `.venv-final` pinned to M4/E8 for final demo, and retain the current Python environment or a separate development venv pinned to scikit-learn 1.8.0 for warning-free E3. No model artifact was changed or reserialized.

## Streamlit startup

Started `app/streamlit_app.py` using `.venv-final` on port 8502 in headless mode and checked `/_stcore/health`: **HTTP 200**. The process was stopped after the check. AppTest covered all five Development pages and verified the Final lock. This does not verify an unlocked M4/E8 UI flow; Final Mode remained pending and no selected test row was scored.

## Scope and remaining notes

No global Python package changed. No training, threshold change, feature change, model rewrite, final/test-row inference, lock change, commit, push or merge occurred. The only new repository-visible file from this task is this report; `.venv-final` is local and should remain ignored.
