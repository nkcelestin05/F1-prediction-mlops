# F1 Race Outcome Prediction — Production ML Pipeline

An end-to-end, production-style ML system that predicts Formula 1 race outcomes
(podium probability) from historical and live season data — built to demonstrate
MLOps practices (CI/CD, experiment tracking, containerized serving, monitoring),
not just a one-off notebook model.

## Why this project exists

Most F1-prediction portfolio projects are a Jupyter notebook and an accuracy score.
This one is built the way a production ML system actually gets shipped:

- **Reproducible data pipeline** — versioned ingestion from the [FastF1](https://docs.fastf1.dev/) API
- **Feature store pattern** — deterministic, testable feature engineering
- **Experiment tracking** — MLflow for every training run
- **CI/CD** — GitHub Actions runs the tests on every push, and every Monday of the
  season it retrains the model, which is published only if it passes a quality gate
- **Served via API** — FastAPI + Docker, ready to deploy anywhere
- **Evaluation harness** — backtesting across seasons, not just a single train/test split

## Architecture

```
FastF1 API
    │
    ▼
src/ingest/fetch_fastf1_data.py   ──▶  data/raw/*.parquet
    │
    ▼
src/features/build_features.py    ──▶  data/processed/features.parquet
    │
    ▼
src/models/train.py  (MLflow tracked) ──▶  models/model.pkl
    │
    ▼
src/models/evaluate.py  (backtest report)
    │
    ▼
src/serving/app.py  (FastAPI)  ──▶  Docker container ──▶  deployed endpoint
```

## Quickstart

```bash
# 1. Environment
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Ingest data (pulls a season of race + qualifying + lap data via FastF1)
python -m src.ingest.fetch_fastf1_data --seasons 2022 2023 2024 2025

# 3. Build features
python -m src.features.build_features

# 4. Train (logs to MLflow at ./mlruns)
python -m src.models.train

# 5. Evaluate / backtest
python -m src.models.evaluate

# 6. Serve locally
uvicorn src.serving.app:app --reload

# 7. Or run the whole pipeline in one go
bash scripts/run_pipeline.sh
```

## Testing the FastF1 connection

FastF1 needs real internet access. Before running the full pipeline for the
first time, verify the connection works in isolation:

```bash
python scripts/test_fastf1_connection.py
```

This fetches one known, complete past session (2023 Bahrain GP) and prints
each step. If it fails, the error tells you whether it's a network issue, a
FastF1 API/schema change (their `session.results` columns have shifted
between versions before — check `pip show fastf1` against the version pinned
in `requirements.txt`), or a rate limit (FastF1 asks you to space out calls;
`fetch_fastf1_data.py` already sleeps between requests via `--sleep`).

## Predicting an upcoming race

You can't predict a race until qualifying is over — `GridPosition` and
`quali_position` are required inputs and don't exist before Q3 finishes.
The workflow is:

```bash
# 1. Make sure your training data includes the most recent completed races.
#    List EVERY season: ingestion rewrites the data files rather than appending.
#    Seasons already in the FastF1 cache load without API calls.
python -m src.ingest.fetch_fastf1_data --seasons 2022 2023 2024 2025 2026
python -m src.features.build_features
python -m src.models.train --all-data   # train on every season, no holdout

# 2. AFTER qualifying finishes for the target race, predict it:
python -m src.models.predict_upcoming --season 2026 --round 15 --event "Azerbaijan Grand Prix"
```

`--all-data` uses every race for training, which is what you want for a real
prediction. It has no test set, so it logs no metrics. `evaluate.py` and the
dashboard's Backtest tab will refuse to score this model on the holdout season,
which it has already seen. Run plain `python -m src.models.train` again to get
the backtest back.

This prints each driver's podium probability, ranked highest to lowest,
using the same feature pipeline as training — so there's no train/predict
skew. One caveat: it assumes grid position equals qualifying position,
which is usually true but not always (grid penalties for engine changes,
impeding, etc. get applied after quali). Check the official starting grid
once it's published and pass corrections via `grid_position_overrides` in
`predict_upcoming()` if needed.

## Dashboard

```bash
streamlit run src/dashboard/app.py
```

Two tabs:

- **Next race**: finds the next Grand Prix on the FastF1 calendar and shows each
  driver's podium probability, ranked. This only fills in after qualifying, for the
  same reason as `predict_upcoming`. You can also pick any season and round by hand.
- **Backtest**: shows the classifier, the ranker and the "top 3 on the grid"
  baseline on the holdout season: headline top-3 hit rates and correct picks per race.

The dashboard is read-only. It calls `predict_upcoming()` and `evaluate.backtest()`,
so it always shows the same numbers as the CLI, and it does not log drift runs.

## Results

Numbers below come from data ingested in December 2026: 2022–2026, 117 races.

### Holdout season (2025)

Trained on 2022–2024 only (the split never trains on seasons after the holdout),
tested on all 24 races of 2025. *Top-3 hit rate* = the share of the real podium
finishers that appear among a scorer's three picks, averaged over races.

| Scorer | Top-3 hit rate | Avg. correct picks | All 3 correct | ROC-AUC |
|---|---|---|---|---|
| Classifier | 72.2% | 2.17 | 25% | 0.942 |
| Ranker (lambdarank) | 73.6% | 2.21 | 29% | 0.944 |
| Baseline: top 3 on the grid | **75.0%** | 2.25 | 33% | 0.930 |

**Neither model beats the grid baseline on podium picks.** The gaps are 1–2
correct picks out of 72, which is well within noise for a single season. The models
rank the whole field slightly better (higher ROC-AUC), but that doesn't translate
into better top-3 picks. In 2025 the grid was a very strong predictor (McLaren
dominance), and the form features mostly re-learn it. Plausible next steps:
pace features from practice and quali lap times, plus weather (see Known gaps).

### Walk-forward season (2026)

Before **each** 2026 race, both models are retrained on every earlier race and
then predict that race. That's how the model would be used week to week. Round 1
is trained on 2022–2025 only, and by Abu Dhabi the training data includes 22
races of the 2026 rules. The grid is the official starting grid.

```bash
python scripts/walk_forward.py --season 2026
```

| Scorer | Top-3 hit rate | Avg. correct picks | All 3 correct | ROC-AUC |
|---|---|---|---|---|
| Classifier | **62.3%** | 1.87 | 9% | 0.939 |
| Ranker (lambdarank) | 59.4% | 1.78 | 0% | 0.936 |
| Baseline: top 3 on the grid | 59.4% | 1.78 | 17% | 0.917 |

2026 was much harder to call than 2025: the grid baseline drops from 75% to
59%. The classifier is ahead this time,
with 43 correct picks out of 69 against 41 for the grid. That's still only two
picks, so read it as level with the grid rather than a clear win. The grid gets
the whole podium right more often (4 races vs 2), because the models sometimes
swap one front-row car for a driver in form starting further back. That
choice helps on average but costs the occasional perfect call.

Across both seasons the honest summary is: **the models match the grid at
picking podiums, and they don't clearly beat it.** They do rank the whole
field consistently better (ROC-AUC 0.94 vs 0.92–0.93).

### Live backtest: 2026 Azerbaijan Grand Prix

A genuine out-of-sample test. The race took place on 26 September 2026,
after every line of this model was written.
[scripts/live_backtest.py](scripts/live_backtest.py) trains both models only on
the 106 races before Baku (2022 to 2026 round 14). It predicts twice: once with
the qualifying order as the grid (what you could run on Saturday night), and
once with the official starting grid passed in as `grid_position_overrides`.

```bash
python scripts/live_backtest.py --season 2026 --round 15 --event "Azerbaijan Grand Prix"
```

Actual podium: **RUS, VER, HAD**

| Scorer | Predicted top 3 | Correct |
|---|---|---|
| Classifier, grid = quali order | RUS, LEC, HAD | 2/3 |
| Classifier, official grid (overrides) | RUS, LEC, HAD | 2/3 |
| Ranker, grid = quali order | RUS, PIA, LEC | 1/3 |
| Ranker, official grid (overrides) | RUS, PIA, LEC | 1/3 |
| Baseline: top 3 in qualifying | RUS, LEC, PIA | 1/3 |
| Baseline: top 3 on official grid | RUS, LEC, PIA | 1/3 |

**Grid penalties.** The official grid differed from qualifying for 9 drivers.
The largest change was Sainz, who qualified P9 and started P14 (a five-place
drop); the rest moved by 1–3 places as a result. None of the changes touched
the top 8, so the overrides didn't change any pick here. They are still worth
applying: a penalty to a front-row car would.

**What happened.** The classifier got 2/3 and beat both baselines. It picked
Hadjar (P4 on the grid, 43%) over Piastri (P3, 32%), who finished P13. It missed
Verstappen, who climbed from P8 to P2 and got only 2.1%. That is the classic
failure of grid-anchored models: a fast car starting out of position. The ranker
did no better than the baseline. One race is an anecdote, not evidence. Compare
it with the 2025 table above, where the grid narrowly wins.

<details><summary>Full predictions (official grid) vs. result</summary>

| Driver | Team | Grid | Podium prob. | Ranker score | Finished |
|---|---|---|---|---|---|
| RUS | Mercedes | P1 | 98.4% | +1.95 | P1 |
| LEC | Ferrari | P2 | 66.6% | -1.30 | P4 |
| HAD | Red Bull | P4 | 42.8% | -1.58 | P3 |
| ANT | Mercedes | P16 | 33.5% | -2.07 | P5 |
| PIA | McLaren | P3 | 31.7% | -0.65 | P13 |
| NOR | McLaren | P5 | 9.6% | -3.80 | P19 |
| HAM | Ferrari | P6 | 7.1% | -2.24 | P6 |
| VER | Red Bull | P8 | 2.1% | -4.20 | P2 |
| BEA | Haas F1 Team | P10 | 0.5% | -4.40 | P9 |
| GAS | Alpine F1 Team | P7 | 0.4% | -4.08 | P18 |
| BOR | Audi | P17 | 0.3% | -5.57 | P15 |
| LAW | RB F1 Team | P11 | 0.2% | -5.89 | P12 |
| ALB | Williams | P12 | 0.1% | -5.20 | P20 |
| BOT | Cadillac F1 Team | P19 | 0.1% | -6.15 | P16 |
| COL | Alpine F1 Team | P9 | 0.1% | -6.87 | P17 |
| PER | Cadillac F1 Team | P20 | 0.1% | -6.05 | P14 |
| STR | Aston Martin | P22 | 0.1% | -6.78 | P22 |
| LIN | RB F1 Team | P15 | 0.1% | -6.66 | P7 |
| SAI | Williams | P14 | 0.0% | -6.82 | P10 |
| OCO | Haas F1 Team | P13 | 0.0% | -6.66 | P8 |
| HUL | Audi | P18 | 0.0% | -7.43 | P11 |
| ALO | Aston Martin | P21 | 0.0% | -7.49 | P21 |

</details>

### Known gaps

- **Weather is only populated for 2022.** F1's live-timing API refuses requests
  (403). FastF1 falls back to a mirror, which served weather for 2022 races but
  not for 2023 onward. In practice the weather columns are constant from 2023,
  and the model barely uses them.
- **2026 is a new regulation era** with two new team entries (Audi, Cadillac). Only
  14 races from it were available for the Baku replay.

## Docker

```bash
docker build -t f1-predictor .
docker run -p 8000:8000 f1-predictor
```

## Project layout

```
f1-prediction-mlops/
├── src/
│   ├── ingest/fetch_fastf1_data.py   # pulls raw session data from FastF1
│   ├── features/build_features.py    # raw → model-ready feature table
│   ├── models/train.py                # trains + logs to MLflow
│   ├── models/evaluate.py             # backtesting / calibration report
│   ├── serving/app.py                 # FastAPI inference endpoint
│   └── utils/config.py                # shared paths & constants
├── tests/                             # pytest unit tests for feature logic
├── .github/workflows/ci.yml           # lint, test, retrain-on-schedule
├── Dockerfile
├── requirements.txt
└── scripts/run_pipeline.sh
```

## Roadmap / good "next commit" ideas

- [x] Add a LightGBM ranking model (LambdaMART / `lambdarank`) alongside the classifier. `evaluate.py` compares classifier, ranker and a "top 3 on the grid" baseline on per-race top-3 hit rate. The classifier still powers the API because it outputs probabilities.
- [x] Add prediction drift monitoring: each race's predicted probabilities are compared with the training distribution (PSI + KS test) and logged to MLflow. Run `python -m src.monitoring.drift` to replay the holdout season. Runs automatically in `predict_upcoming`.
- [x] Add a Streamlit dashboard for live race-weekend predictions (see [Dashboard](#dashboard))
- [ ] Add SHAP-based explainability to the API response
- [x] Wire GitHub Actions to retrain automatically after each race. Mondays
  March–December: ingest all seasons (FastF1 cache kept between runs), holdout
  backtest, then a **quality gate**. The gate is a walk-forward over the last 10
  races (`scripts/walk_forward.py --last 10 --gate-tolerance 0.10`), and the job
  fails if the classifier falls more than 10 points of top-3 hit rate below the
  grid baseline. Only then is the `--all-data` model trained and uploaded as a
  build artifact. The first run, with an empty cache, takes about 2–3 hours
  because of FastF1's rate limit. Deployment of the artifact isn't automated yet.

## Data source

This project uses [FastF1](https://docs.fastf1.dev/), an open-source Python library
for F1 timing, telemetry and session data. Data is cached locally under `data/raw/`
via FastF1's built-in cache to avoid hammering the API on repeated runs.
