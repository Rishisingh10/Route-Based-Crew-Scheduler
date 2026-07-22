import pandas as pd
from ortools.sat.python import cp_model


def run_solver(crew_df, flights_df, model, feats):
    crew_df = crew_df.copy()
    crew_df['fatigue_prob'] = model.predict_proba(crew_df[feats])[:, 1]
    crew_df['ml_flag'] = model.predict(crew_df[feats])

    sm = cp_model.CpModel()
    assign = {}
    costs = []

    c_list = crew_df.to_dict('records')
    f_list = flights_df.to_dict('records')

    for c in c_list:
        for f in f_list:
            assign[(c['crew_id'], f['flight_id'])] = sm.NewBoolVar(f"a_{c['crew_id']}_{f['flight_id']}")

    for f in f_list:
        caps = [assign[(c['crew_id'], f['flight_id'])] for c in c_list if c['role'] == 'Captain']
        fos = [assign[(c['crew_id'], f['flight_id'])] for c in c_list if c['role'] == 'First_Officer']
        sm.AddExactlyOne(caps)
        sm.AddExactlyOne(fos)

    for c in c_list:
        sm.AddAtMostOne([assign[(c['crew_id'], f['flight_id'])] for f in f_list])

    for c in c_list:
        for f in f_list:
            v = assign[(c['crew_id'], f['flight_id'])]
            if c['ml_flag'] == 1 or (c['flight_hours_7_days'] + f['duration_hours']) > 35:
                sm.Add(v == 0)
                continue

            cost = 8500 if c['base_station'] != f['departure_base'] else 0
            cost += int(c['fatigue_prob'] * 10000)
            costs.append(v * cost)

    sm.Minimize(sum(costs))
    solver = cp_model.CpSolver()
    status = solver.Solve(sm)

    roster = []
    total_cost = 0
    if status in [cp_model.OPTIMAL, cp_model.FEASIBLE]:
        total_cost = solver.ObjectiveValue()
        for c in c_list:
            for f in f_list:
                if solver.Value(assign[(c['crew_id'], f['flight_id'])]):
                    roster.append({
                        'Flight': f['flight_id'],
                        'Route': f"{f['departure_base']} → {f['arrival_base']}",
                        'Role': c['role'],
                        'Crew ID': c['crew_id'],
                        'Pilot Base': c['base_station'],
                        'Fatigue Risk': f"{c['fatigue_prob']:.1%}"
                    })

    return pd.DataFrame(roster), total_cost, crew_df