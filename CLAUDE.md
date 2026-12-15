# CLAUDE.md

F1 podium prediction. Pipeline: ingest (FastF1) → build_features → train → evaluate.

## Leakage rules (do not break these)

- **Split by season, never randomly.** Train on seasons strictly *before*
  `HOLDOUT_SEASON` and test on that season (`temporal_train_test_split` in
  `src/models/train.py`). Never shuffle rows across races or seasons. The
  whole-race random fallback exists only for data that lacks the holdout season;
  never report metrics from it.
- **Features may only use information known before the race starts.** That means
  qualifying, the official grid and results from *earlier* races. Never use the
  race's own Position, Points or Status.
- Every rolling, expanding or cumulative feature must `shift(1)` *inside its
  group* (`groupby(...)[col].transform(...)`). Team features are aggregated per
  (team, race) before shifting, so a teammate's result in the same race can't leak.
- `finish_position` is a label for the ranker, never a model input.
- When predicting or replaying a race, history must stop *before* that race
  (`_before()` in `src/models/predict_upcoming.py`).
- Any new feature needs a test in `tests/test_features.py` showing it ignores
  the current race's result.

## Working conventions

- Report metrics honestly against the "top 3 on the grid" baseline.
- Don't change the architecture without asking. Ask before anything that runs
  longer than a few minutes: full ingestion takes about 2 hours because of
  FastF1's 500 calls/hour limit.
- Use `venv\Scripts\python.exe` (Python 3.12). Pinned: numpy<2, pyarrow 15,
  mlflow 2.15. Run `pytest tests/` before committing.
