"""Run with python -m streamlit run ui/Home.py from the repository root."""
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

# Streamlit may place only ui/ on the module search path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.forecast import daily, evaluate, load_data, scores  # noqa: E402


@st.cache_data(show_spinner="Fitting the forecast…", max_entries=16)
def score(series: pd.Series) -> pd.DataFrame:
    return evaluate(series)


def queue_projection(arrivals, capacity, opening):
    """Carry unserved work forward. Unused capacity expires each evening."""
    pending = opening
    backlog = []
    for volume in arrivals:
        pending = max(0.0, pending + volume - capacity)
        backlog.append(pending)
    return backlog


st.set_page_config(page_title="Service demand | Urban Analytics", layout="wide")
st.caption("URBAN ANALYTICS SUITE   /   SERVICE PLANNING")
st.title("Municipal service demand")
st.write("Compare next week's expected workload with daily capacity. "
         "All requests in this exercise are simulated.")

try:
    frame = load_data()
    st.sidebar.header("Request filters")
    area = st.sidebar.selectbox("Area", ["All", *sorted(frame.area.unique())])
    category = st.sidebar.selectbox("Category", ["All", *sorted(frame.category.unique())])
    observations = daily(frame, area, category)
    result = score(observations)
except (OSError, ValueError, RuntimeError) as exc:
    st.error(f"Unable to calculate a forecast. Check the daily input data. {exc}")
    st.stop()

test = result.loc[result.phase == "test"].set_index("date")
future = result.loc[result.phase == "forecast"].set_index("date")
names = {"arma": "ARMA", "baseline": "Previous week"}
errors = scores(result)
method = st.sidebar.radio("Planning method", list(names.values()))
chosen = "arma" if method == "ARMA" else "baseline"
arrivals = future[chosen]
st.sidebar.caption("The previous-week benchmark repeats the last seven observed days.")
st.sidebar.divider()
st.sidebar.caption(f"{len(observations)} days of history · "
                   f"{observations.index.min():%d %b} – {observations.index.max():%d %b %Y}")

st.subheader(f"{area if area != 'All' else 'All areas'} · "
             f"{category if category != 'All' else 'All services'}")
total = arrivals.sum()
last_week = observations.iloc[-7:].sum()
summary = st.columns(3)
summary[0].metric("Previous 7 days", f"{last_week:,.0f}")
summary[1].metric("Next 7 days", f"{total:,.0f}", f"{total - last_week:+,.0f} requests",
                  delta_color="off")
summary[2].metric("Busiest forecast day", f"{arrivals.idxmax():%a %d %b}",
                  f"{arrivals.max():,.0f} expected", delta_color="off")

plan, check, history = st.tabs(["Capacity planner", "Forecast check", "Daily history"])
with plan:
    st.caption(f"{future.index.min():%d %b} – {future.index.max():%d %b %Y} · {method}")
    left, right = st.columns(2)
    capacity = left.number_input(
        "Daily completion capacity", min_value=0,
        value=int(round(last_week / 7)), step=1, key=f"capacity-{area}-{category}"
    )
    opening = right.number_input("Starting backlog", min_value=0, value=0, step=1,
                                 key=f"opening-{area}-{category}")
    scenario = pd.DataFrame({"Expected requests": arrivals, "Capacity": capacity})
    scenario["Closing backlog"] = queue_projection(arrivals, capacity, opening)
    st.bar_chart(scenario[["Expected requests", "Capacity"]], stack=False,
                 color=["#146B68", "#DB8945"], height=280)
    st.metric("Estimated closing backlog", f"{scenario['Closing backlog'].iloc[-1]:,.0f}")
    st.caption("Unfinished requests carry over to the next day. Spare capacity expires each "
               "evening. Calculations use unrounded expected volumes and equal staffing every day.")
    st.dataframe(scenario.round(1), width="stretch")
    st.download_button("Download capacity plan", scenario.to_csv(date_format="%Y-%m-%d"),
                       f"{area}-{category}-{chosen}-plan.csv", "text/csv")

with check:
    st.subheader("How did each method perform?")
    st.write(f"Both methods forecast {test.index.min():%d %b} – {test.index.max():%d %b %Y} "
             "without seeing any requests from those seven days.")
    for col, (key, name) in zip(st.columns(2), names.items()):
        col.metric(f"{name} MAE", f"{errors[key]['mae']:,.2f}")
        col.caption(f"Root mean squared error · {errors[key]['rmse']:,.2f}")
    st.caption("Mean absolute error (MAE) measures requests per day. Lower is better. "
               "One test week cannot establish which method will perform best in future.")
    with st.expander("How the forecast works"):
        st.write("The model learns a typical Monday, Tuesday and so on from past counts. "
                 "An ARMA(1,1) model forecasts deviations from these weekday averages. "
                 "The planner refits on all observed days after scoring the test week.")
    st.line_chart(test[["actual", *names]].rename(columns={"actual": "Observed", **names}),
                  color=["#146B68", "#DB8945", "#536394"], height=290)
    st.dataframe(test[["actual", *names]].rename(columns={"actual": "Observed", **names}).round(2),
                 width="stretch")
    st.download_button("Download forecast and evaluation", result.to_csv(index=False, date_format="%Y-%m-%d"),
                       f"{area}-{category}-forecast.csv", "text/csv")

with history:
    st.subheader("Daily requests")
    st.line_chart(observations.rename("Requests"), color="#146B68", height=300)
    st.download_button("Download daily history",
                       observations.rename("count").to_csv(index_label="date", date_format="%Y-%m-%d"),
                       f"{area}-{category}-history.csv", "text/csv")
