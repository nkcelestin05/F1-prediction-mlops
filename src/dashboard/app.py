"""
Streamlit dashboard: podium predictions for the next race + backtest results.

Run from the project root:
    streamlit run src/dashboard/app.py

It is a read-only view over the same code the pipeline uses:
  - "Next race" calls src.models.predict_upcoming.predict_upcoming (same feature
    pipeline as training, so no train/serve skew).
  - "Backtest" calls src.models.evaluate.backtest (the exact numbers that
    `python -m src.models.evaluate` prints).
It does not train or ingest anything, and it doesn't log drift (viewing the page
repeatedly shouldn't create MLflow runs; predict_upcoming's CLI does that).
"""
import sys
from datetime import date
from pathlib import Path

# `streamlit run src/dashboard/app.py` puts src/dashboard on sys.path, not the
# project root, so make `import src...` work the same way it does for `python -m`.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.models.evaluate import backtest, holdout_leak_reason  # noqa: E402
from src.models.predict_upcoming import find_next_race, predict_upcoming  # noqa: E402
from src.utils.config import HOLDOUT_SEASON, MODEL_FILE  # noqa: E402

st.set_page_config(page_title="F1 podium predictor", layout="wide")

# --- Chart colours ------------------------------------------------------------
# One fixed colour per scorer (colour follows the entity, never its rank).
# Palette checked for colour-blind separation in both light and dark themes.
PALETTE = {
    "light": {"classifier": "#257de0", "ranker": "#f47230", "grid baseline": "#00b894",
              "bar": "#257de0", "grid": "#e7e7e7", "axis": "#c2c2c2", "ink2": "#666666"},
    "dark": {"classifier": "#338ced", "ranker": "#e76624", "grid baseline": "#00a888",
             "bar": "#338ced", "grid": "#303030", "axis": "#474747", "ink2": "#9c9c9c"},
}
SCORERS = ["classifier", "ranker", "grid baseline"]


def _theme() -> dict:
    try:
        mode = st.context.theme.type or "light"
    except AttributeError:
        mode = "light"
    return PALETTE["dark" if mode == "dark" else "light"]


def _style(chart: alt.Chart, colors: dict) -> alt.Chart:
    """Recessive axes and hairline grid so the data marks carry the chart."""
    return (
        chart.configure_axis(gridColor=colors["grid"], domainColor=colors["axis"],
                             tickColor=colors["axis"], labelColor=colors["ink2"],
                             titleColor=colors["ink2"], titleFontWeight="normal")
        .configure_legend(labelColor=colors["ink2"], titleColor=colors["ink2"], orient="top")
        .configure_view(stroke=None)
    )


# --- Data (cached) ----------------------------------------------------------------
@st.cache_data(ttl=6 * 3600, show_spinner="Checking the F1 calendarâ€¦")
def load_next_race(today: date) -> dict | None:
    return find_next_race(today)


@st.cache_data(ttl=1800, show_spinner="Fetching qualifying and scoring driversâ€¦")
def load_predictions(season: int, round_number: int, event_name: str) -> pd.DataFrame:
    return predict_upcoming(season, round_number, event_name, log_drift=False)


@st.cache_data(show_spinner="Running backtestâ€¦")
def load_backtest(model_mtime: float):  # mtime in the key -> refresh after retraining
    return backtest()


# --- Sections ---------------------------------------------------------------------
def next_race_section(colors: dict) -> None:
    st.header("Next race")
    next_race = load_next_race(date.today())

    with st.expander("Pick a different race", expanded=next_race is None):
        c1, c2, c3 = st.columns([1, 1, 3])
        season = c1.number_input("Season", 2018, 2100,
                                 value=next_race["season"] if next_race else date.today().year)
        round_number = c2.number_input("Round", 1, 30, value=next_race["round"] if next_race else 1)
        event_name = c3.text_input("Event name (as in the FastF1 calendar)",
                                   value=next_race["event_name"] if next_race else "")

    if not event_name:
        st.info("No upcoming race found in the calendar. Enter a race above.")
        return

    when = f" Â· race day {next_race['race_date']:%d %b %Y}" if (
        next_race and next_race["season"] == season and next_race["round"] == round_number) else ""
    st.subheader(f"{event_name} â€” {season}, round {round_number}{when}")

    try:
        preds = load_predictions(int(season), int(round_number), event_name)
    except Exception as exc:
        st.info(
            "No predictions yet. The model needs qualifying results (grid and quali "
            "position are inputs), so they appear once qualifying has finished.\n\n"
            f"Details: {exc}"
        )
        return

    preds = preds.reset_index(names="predicted_rank")
    st.caption("Podium probability per driver, ranked. Grid position assumed equal to "
               "qualifying position (grid penalties aren't applied here).")

    # Ranked horizontal bars, one hue: the job is comparing magnitudes across drivers.
    bars = (
        alt.Chart(preds)
        .mark_bar(color=colors["bar"], cornerRadiusEnd=4, height={"band": 0.7})
        .encode(
            y=alt.Y("Abbreviation:N", sort="-x", title=None),
            x=alt.X("podium_probability:Q", title="Podium probability",
                    axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            tooltip=[
                alt.Tooltip("Abbreviation:N", title="Driver"),
                alt.Tooltip("TeamName:N", title="Team"),
                alt.Tooltip("GridPosition:Q", title="Grid"),
                alt.Tooltip("podium_probability:Q", title="Podium probability", format=".1%"),
            ],
        )
    )
    labels = bars.mark_text(align="left", dx=4, color=colors["ink2"]).encode(
        text=alt.Text("podium_probability:Q", format=".0%"))
    st.altair_chart(_style((bars + labels).properties(height=28 * len(preds)), colors),
                    width="stretch")

    with st.expander("Table"):
        st.dataframe(
            preds[["predicted_rank", "Abbreviation", "TeamName", "GridPosition", "podium_probability"]],
            hide_index=True,
            column_config={"podium_probability": st.column_config.ProgressColumn(
                "Podium probability", format="%.2f", min_value=0.0, max_value=1.0)},
        )


def backtest_section(colors: dict) -> None:
    st.header(f"Backtest â€” season {HOLDOUT_SEASON}")
    st.caption("Each race of the holdout season, predicted using only information "
               "from before that race. Metric: how many of the real podium finishers "
               "were in the scorer's top 3.")

    result = load_backtest(MODEL_FILE.stat().st_mtime if MODEL_FILE.exists() else 0.0)
    if result is None and (reason := holdout_leak_reason()):
        st.warning(reason)
        return
    if result is None:
        st.warning("No backtest available yet. Run the pipeline first: ingest â†’ "
                   "`python -m src.features.build_features` â†’ `python -m src.models.train`.")
        return
    summary, races = result
    summary = summary.set_index("scorer")
    grid_rate = summary.loc["grid baseline", "top3_hit_rate"]

    # Headline numbers: a KPI row, not a 3-bar chart.
    cols = st.columns(3)
    for col, name in zip(cols, SCORERS):
        rate = summary.loc[name, "top3_hit_rate"]
        delta = None if name == "grid baseline" else f"{(rate - grid_rate) * 100:+.1f} pts vs grid"
        col.metric(f"{name.capitalize()} â€” top-3 hit rate", f"{rate:.1%}", delta=delta)
        col.caption(f"All 3 correct in {summary.loc[name, 'all_3_correct']:.0%} of races Â· "
                    f"ROC-AUC {summary.loc[name, 'roc_auc']:.3f}")

    # Per-race correct picks, grouped bars: one fixed colour per scorer.
    long = races.melt(id_vars=["season", "round", "event_name", "actual_podium"],
                      value_vars=SCORERS, var_name="scorer", value_name="correct_picks")
    color = alt.Color("scorer:N", title=None, sort=SCORERS,
                      scale=alt.Scale(domain=SCORERS, range=[colors[s] for s in SCORERS]))
    chart = (
        alt.Chart(long)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("round:O", title="Round", axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("scorer:N", sort=SCORERS),
            y=alt.Y("correct_picks:Q", title="Correct podium picks",
                    scale=alt.Scale(domain=[0, 3]), axis=alt.Axis(values=[0, 1, 2, 3])),
            color=color,
            tooltip=[
                alt.Tooltip("event_name:N", title="Race"),
                alt.Tooltip("scorer:N", title="Scorer"),
                alt.Tooltip("correct_picks:Q", title="Correct picks (of 3)"),
                alt.Tooltip("actual_podium:N", title="Actual podium"),
            ],
        )
        .properties(height=320)
    )
    st.subheader("Correct picks per race")
    st.altair_chart(_style(chart, colors), width="stretch")

    with st.expander("Per-race table"):
        st.dataframe(races[["round", "event_name", "actual_podium", *SCORERS]], hide_index=True)
    with st.expander("All metrics"):
        st.dataframe(summary.round(3))


def main() -> None:
    st.title("F1 podium predictor")
    colors = _theme()
    tab_next, tab_backtest = st.tabs(["Next race", "Backtest"])
    with tab_next:
        if not MODEL_FILE.exists():
            st.warning("No trained model yet. Run `python -m src.models.train` first.")
        else:
            next_race_section(colors)
    with tab_backtest:
        backtest_section(colors)


main()
