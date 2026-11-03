import pandas as pd
from ortools.sat.python import cp_model

MAX_FLIGHT_HOURS_7_DAYS = 35.0
MIN_REST_HOURS = 10.0


def validate_schedule(roster, flights, crew):
    issues = []
    if roster.empty:
        return ["No assignments were produced."]

    counts = roster.groupby(["flight_id", "Role"]).size()
    for fid in flights["flight_id"]:
        if counts.get((fid, "Captain"), 0) != 1:
            issues.append(f"{fid}: must have exactly one Captain.")
        if counts.get((fid, "First_Officer"), 0) != 1:
            issues.append(f"{fid}: must have exactly one First Officer.")

    crew_map = crew.set_index("crew_id").to_dict("index")
    for cid, assignments in roster.groupby("Crew ID"):
        assignments = assignments.sort_values("departure_time")
        for i in range(1, len(assignments)):
            prev, curr = assignments.iloc[i - 1], assignments.iloc[i]
            rest = (curr["departure_time"] - prev["arrival_time"]).total_seconds() / 3600
            if rest < MIN_REST_HOURS:
                issues.append(
                    f"{cid}: only {rest:.1f} hours rest between "
                    f"{prev['flight_id']} and {curr['flight_id']}."
                )

        times = assignments["departure_time"].tolist()
        durations = assignments["duration_hours"].tolist()
        for anchor in times:
            end = anchor + pd.Timedelta(days=7)
            total = sum(d for dep, d in zip(times, durations) if anchor <= dep < end)
            if total > MAX_FLIGHT_HOURS_7_DAYS + 1e-6:
                issues.append(
                    f"{cid}: {total:.1f} flight hours in a rolling 7-day window "
                    f"starting {anchor} (limit {MAX_FLIGHT_HOURS_7_DAYS:.1f})."
                )
                break

        if int(crew_map[cid].get("ml_flag", 0)) == 1:
            issues.append(f"{cid}: fatigue model flagged this crew member.")

    return issues


def run_solver(crew_df, flights_df, model, feats):
    crew = crew_df.copy().reset_index(drop=True)
    flights = flights_df.copy().reset_index(drop=True)

    if flights.empty:
        return pd.DataFrame(), 0.0, crew, ["No flights selected."]

    required = {
        "flight_id", "departure_base", "arrival_base",
        "departure_time", "arrival_time", "duration_hours"
    }
    missing = required - set(flights.columns)
    if missing:
        raise ValueError(f"Flight data missing columns: {sorted(missing)}")

    crew["fatigue_probability"] = model.predict_proba(crew[feats])[:, 1]
    crew["ml_flag"] = (model.predict(crew[feats])).astype(int)

    cp = cp_model.CpModel()
    assign = {}
    objective = []
    crew_records = crew.to_dict("records")
    flight_records = flights.to_dict("records")

    for c in crew_records:
        for f in flight_records:
            assign[(c["crew_id"], f["flight_id"])] = cp.NewBoolVar(
                f"x_{c['crew_id']}_{f['flight_id']}"
            )

    for f in flight_records:
        captains = [assign[(c["crew_id"], f["flight_id"])] for c in crew_records if c["role"] == "Captain"]
        first_officers = [assign[(c["crew_id"], f["flight_id"])] for c in crew_records if c["role"] == "First_Officer"]
        if not captains or not first_officers:
            return pd.DataFrame(), 0.0, crew, ["No Captain or First Officer candidates."]
        cp.AddExactlyOne(captains)
        cp.AddExactlyOne(first_officers)

    for c in crew_records:
        for f in flight_records:
            v = assign[(c["crew_id"], f["flight_id"])]
            hours = float(c.get("flight_hours_7_days", 0))
            if int(c["ml_flag"]) == 1 or hours + float(f["duration_hours"]) > MAX_FLIGHT_HOURS_7_DAYS:
                cp.Add(v == 0)

        for i in range(len(flight_records)):
            for j in range(i + 1, len(flight_records)):
                f1, f2 = flight_records[i], flight_records[j]
                if pd.Timestamp(f2["departure_time"]) < pd.Timestamp(f1["departure_time"]):
                    f1, f2 = f2, f1
                rest = (pd.Timestamp(f2["departure_time"]) - pd.Timestamp(f1["arrival_time"])).total_seconds() / 3600
                if rest < MIN_REST_HOURS:
                    cp.Add(
                        assign[(c["crew_id"], f1["flight_id"])] +
                        assign[(c["crew_id"], f2["flight_id"])] <= 1
                    )

        for f in flight_records:
            v = assign[(c["crew_id"], f["flight_id"])]
            base_cost = 8500 if c["base_station"] != f["departure_base"] else 0
            risk_cost = int(float(c["fatigue_probability"]) * 10000)
            objective.append(v * (base_cost + risk_cost))

    for c in crew_records:
        for anchor in flight_records:
            start = pd.Timestamp(anchor["departure_time"])
            end = start + pd.Timedelta(days=7)
            terms = []
            for f in flight_records:
                dep = pd.Timestamp(f["departure_time"])
                if start <= dep < end:
                    terms.append(
                        assign[(c["crew_id"], f["flight_id"])] *
                        int(round(float(f["duration_hours"]) * 100))
                    )
            if terms:
                cp.Add(sum(terms) <= int(MAX_FLIGHT_HOURS_7_DAYS * 100))

    cp.Minimize(sum(objective))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 20.0
    status = solver.Solve(cp)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return pd.DataFrame(), 0.0, crew, [f"No feasible schedule. Solver status: {solver.StatusName(status)}"]

    rows = []
    for c in crew_records:
        for f in flight_records:
            if solver.Value(assign[(c["crew_id"], f["flight_id"])]):
                rows.append({
                    "flight_id": f["flight_id"],
                    "Flight": f["flight_id"],
                    "Route": f"{f['departure_base']} → {f['arrival_base']}",
                    "Role": c["role"],
                    "Crew ID": c["crew_id"],
                    "Pilot Base": c["base_station"],
                    "Fatigue Risk": f"{c['fatigue_probability']:.1%}",
                    "fatigue_probability": float(c["fatigue_probability"]),
                    "departure_time": pd.Timestamp(f["departure_time"]),
                    "arrival_time": pd.Timestamp(f["arrival_time"]),
                    "duration_hours": float(f["duration_hours"]),
                })

    roster = pd.DataFrame(rows)
    issues = validate_schedule(roster, flights, crew)
    return roster, float(solver.ObjectiveValue()), crew, issues
