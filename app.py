import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from ml_engine import prep_ml, get_flights
from optimizer import run_solver


st.set_page_config(page_title="AeroRoster AI | Crew Scheduler", page_icon="✈️", layout="wide")


@st.cache_resource
def load_ml():
    return prep_ml()


@st.cache_data
def load_flights():
    return get_flights()


try:
    crew_all, clf, feats, explainer = load_ml()
    flights_all = load_flights()
except Exception as exc:
    st.error("Could not load model or flight data.")
    st.exception(exc)
    st.stop()


st.title("✈️ AeroRoster AI")
st.caption("Prototype crew scheduling, fatigue-risk scoring, and schedule validation.")

bases = ["DEL", "BOM", "BLR", "HYD"]
left, right = st.columns(2)

with left:
    departure = st.selectbox("Departure Base", bases)
with right:
    arrival = st.selectbox("Arrival Base", [b for b in bases if b != departure])

route_flights = flights_all[
    (flights_all["departure_base"] == departure)
    & (flights_all["arrival_base"] == arrival)
].copy()
local_crew = crew_all[crew_all["base_station"] == departure].copy()

route_key = (departure, arrival)
if st.session_state.get("route_key") != route_key:
    for key in ["roster", "solver_cost", "evaluated_crew", "validation_issues"]:
        st.session_state.pop(key, None)
    st.session_state["route_key"] = route_key

st.divider()
m1, m2, m3 = st.columns(3)
m1.metric("Flights on Route", len(route_flights))
m2.metric("Local Crew", len(local_crew))
m3.metric("Route", f"{departure} → {arrival}")

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Flight List")
    if route_flights.empty:
        st.info("No generated flights match this route.")
    else:
        st.dataframe(
            route_flights[["flight_id", "departure_time", "arrival_time", "duration_hours"]],
            width="stretch",
            hide_index=True,
        )

    st.subheader("Crew Availability")
    a, b = st.columns(2)
    a.metric("Captains", int((local_crew["role"] == "Captain").sum()))
    b.metric("First Officers", int((local_crew["role"] == "First_Officer").sum()))

    with st.expander("View local crew"):
        st.dataframe(local_crew, width="stretch", hide_index=True)

    if st.button("Generate and Validate Schedule", type="primary", use_container_width=True):
        if route_flights.empty:
            st.error("No flights available for this route.")
        elif not (local_crew["role"] == "Captain").any() or not (local_crew["role"] == "First_Officer").any():
            st.error("Need at least one Captain and one First Officer.")
        else:
            try:
                with st.spinner("Optimizing assignments and validating constraints..."):
                    roster, cost, evaluated_crew, issues = run_solver(local_crew, route_flights, clf, feats)
                st.session_state["roster"] = roster
                st.session_state["solver_cost"] = cost
                st.session_state["evaluated_crew"] = evaluated_crew
                st.session_state["validation_issues"] = issues
            except Exception as exc:
                st.error("Schedule generation failed.")
                st.exception(exc)

with col2:
    st.subheader("Generated Roster")
    roster = st.session_state.get("roster")
    if roster is None:
        st.info("Choose a route and generate a schedule.")
    elif roster.empty:
        st.warning("No feasible schedule was generated.")
    else:
        st.dataframe(roster, width="stretch", hide_index=True)
        st.metric("Optimization Cost", round(st.session_state.get("solver_cost", 0), 2))
        st.download_button(
            "Download roster CSV",
            roster.to_csv(index=False).encode("utf-8"),
            file_name=f"aeroroster_{departure}_{arrival}.csv",
            mime="text/csv",
        )

    if "validation_issues" in st.session_state:
        issues = st.session_state["validation_issues"]
        st.subheader("Schedule Validation")
        if not issues:
            st.success("All implemented prototype checks passed for this roster.")
        else:
            st.error(f"{len(issues)} validation issue(s) found.")
            for issue in issues:
                st.write(f"- {issue}")

st.divider()
st.subheader("Explainable AI Insights")

evaluated = st.session_state.get("evaluated_crew")
if evaluated is None:
    st.info("Generate a schedule to view crew risk analysis.")
else:
    flagged = evaluated[evaluated["ml_flag"] == 1].copy()
    if flagged.empty:
        st.success("No crew were flagged by the demo fatigue model.")
    else:
        pilot_id = st.selectbox("Flagged crew member", flagged["crew_id"].tolist())
        row = flagged[flagged["crew_id"] == pilot_id].iloc[0]
        try:
            shap_result = explainer(row[feats].to_frame().T)
            values = shap_result.values
            if values.ndim == 3:
                values = values[0, :, 1]
            elif values.ndim == 2:
                values = values[0]
            else:
                values = values.flatten()

            names = {
                "flight_hours_7_days": "Flight hours in 7 days",
                "wocl_crossings_7_days": "Night crossings in 7 days",
                "consecutive_early_starts": "Consecutive early starts",
                "time_zones_crossed": "Time zones crossed",
                "reported_sleep_quality": "Reported sleep quality",
            }
            contributions = sorted(zip(feats, values), key=lambda x: abs(x[1]), reverse=True)
            st.write(f"Predicted demo fatigue risk: {row['fatigue_probability']:.1%}")
            for feature, value in contributions[:2]:
                direction = "increased" if value > 0 else "decreased"
                st.write(f"{names.get(feature, feature)} {direction} the model output (SHAP {value:.3f}).")

            chart = pd.DataFrame({
                "Feature": [names.get(f, f) for f, _ in contributions],
                "SHAP value": [v for _, v in contributions],
            }).sort_values("SHAP value")

            fig, ax = plt.subplots(figsize=(8, 4))
            ax.barh(chart["Feature"], chart["SHAP value"])
            ax.axvline(0, linestyle="--", linewidth=1)
            ax.set_xlabel("Contribution to model output")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        except Exception as exc:
            st.error("Could not calculate SHAP explanation.")
            st.exception(exc)

st.divider()
st.caption(
    "Research prototype using synthetic data and selected scheduling checks. "
    "It is not certified for operational aviation use and does not establish complete DGCA compliance."
)
