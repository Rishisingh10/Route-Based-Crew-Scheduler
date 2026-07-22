import streamlit as st
import pandas as pd
import shap
import matplotlib.pyplot as plt
from ml_engine import prep_ml, get_flights
from optimizer import run_solver

st.set_page_config(page_title="Operations Scheduler", layout="wide")


@st.cache_resource
def load_ml():
    return prep_ml()


@st.cache_data
def load_flights():
    return get_flights()


crew_all, clf, feats, explainer = load_ml()
flights_all = load_flights()

st.title("Route-Based Crew Scheduler")

c1, c2 = st.columns(2)
with c1:
    sel_dep = st.selectbox("Select Departure", ['DEL', 'BOM', 'BLR', 'HYD'])
with c2:
    sel_arr = st.selectbox("Select Arrival", [b for b in ['DEL', 'BOM', 'BLR', 'HYD'] if b != sel_dep])

filtered_flights = flights_all[(flights_all['departure_base'] == sel_dep) & (flights_all['arrival_base'] == sel_arr)]
filtered_crew = crew_all[crew_all['base_station'] == sel_dep]

st.divider()

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader(f"Available Flights ({len(filtered_flights)})")
    st.dataframe(filtered_flights[['flight_id', 'duration_hours']], width="stretch", hide_index=True)

    st.subheader(f"Available Local Crew ({len(filtered_crew)})")
    st.metric("Captains", len(filtered_crew[filtered_crew['role'] == 'Captain']))
    st.metric("First Officers", len(filtered_crew[filtered_crew['role'] == 'First_Officer']))

    with st.expander("View Raw Crew Dataset"):
        st.dataframe(filtered_crew, width="stretch", hide_index=True)

    if st.button("Generate Schedule", type="primary", use_container_width=True):
        if not filtered_flights.empty:
            r, c, ec = run_solver(filtered_crew, filtered_flights, clf, feats)
            st.session_state.update({'roster': r, 'cost': c, 'eval_crew': ec})
        else:
            st.error("No flights available for this route.")

with col2:
    if 'roster' in st.session_state and not st.session_state['roster'].empty:
        st.subheader("Generated Roster")
        st.dataframe(st.session_state['roster'], width="stretch", hide_index=True)
    elif 'roster' in st.session_state:
        st.warning("Solver could not find a valid schedule. Constraints might be too tight.")

st.divider()
st.subheader("Explainable AI Insights")

if 'eval_crew' in st.session_state:
    bad_crew = st.session_state['eval_crew'][st.session_state['eval_crew']['ml_flag'] == 1]
    if not bad_crew.empty:
        pid = st.selectbox("Select Flagged Pilot to Analyze:", bad_crew['crew_id'].tolist())
        p_data = bad_crew[bad_crew['crew_id'] == pid].iloc[0]

        sv = explainer(p_data[feats].to_frame().T)
        shap_vals = sv[0, :, 1].values if len(sv.shape) == 3 else sv[0].values

        impacts = sorted(zip(feats, shap_vals), key=lambda x: abs(x[1]), reverse=True)
        top_1 = impacts[0]
        top_2 = impacts[1]

        friendly_names = {
            'flight_hours_7_days': 'High Weekly Flight Hours',
            'wocl_crossings_7_days': 'Multiple Night Flights',
            'consecutive_early_starts': 'Consecutive Early Starts',
            'time_zones_crossed': 'Time Zones Crossed',
            'reported_sleep_quality': 'Poor Sleep Quality'
        }

        st.error(
            f"**AI Decision Summary:** The system prevented pilot {pid} from flying primarily due to {friendly_names.get(top_1[0])} and {friendly_names.get(top_2[0])}. These factors combined to push their fatigue risk beyond acceptable safety thresholds.")

        with st.expander("View Simplified Risk Breakdown Graph"):
            chart_data = pd.DataFrame({
                'Risk Contribution': shap_vals
            }, index=[friendly_names.get(f, f) for f in feats]).sort_values('Risk Contribution')

            st.bar_chart(chart_data)
    else:
        st.success("All assigned crew members passed the AI safety checks.")