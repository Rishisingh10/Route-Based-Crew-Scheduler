import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import shap


def prep_ml():
    np.random.seed(42)
    n = 1000
    df = pd.DataFrame({
        'crew_id': [f"PLT_{i}" for i in range(1000, 1000 + n)],
        'role': np.random.choice(['Captain', 'First_Officer'], n, p=[0.5, 0.5]),
        'base_station': np.random.choice(['DEL', 'BOM', 'BLR', 'HYD'], n),
        'flight_hours_7_days': np.random.normal(25, 5, n).clip(0, 34),
        'wocl_crossings_7_days': np.random.choice([0, 1, 2, 3], n, p=[0.5, 0.3, 0.15, 0.05]),
        'consecutive_early_starts': np.random.choice([0, 1, 2, 3], n, p=[0.6, 0.2, 0.1, 0.1]),
        'time_zones_crossed': np.random.choice([0, 1, 2, 3], n, p=[0.7, 0.15, 0.1, 0.05]),
        'reported_sleep_quality': np.random.normal(7, 1.5, n).clip(1, 10).astype(int)
    })

    base = (df['flight_hours_7_days'] / 35) * 30
    wocl = df['wocl_crossings_7_days'] * 15
    early = df['consecutive_early_starts'] * 10
    tz = df['time_zones_crossed'] * 5
    sleep = (10 - df['reported_sleep_quality']) * 4

    df['fatigue_score'] = (base + wocl + early + tz + sleep).clip(0, 100)
    df['unfit_for_duty'] = (df['fatigue_score'] > 75).astype(int)

    feats = ['flight_hours_7_days', 'wocl_crossings_7_days', 'consecutive_early_starts', 'time_zones_crossed',
             'reported_sleep_quality']
    clf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    clf.fit(df[feats], df['unfit_for_duty'])

    return df, clf, feats, shap.Explainer(clf, df[feats])


def get_flights():
    np.random.seed(101)
    bases = ['DEL', 'BOM', 'BLR', 'HYD']
    n_flights = 50
    deps = np.random.choice(bases, n_flights)
    arrs = [np.random.choice([b for b in bases if b != d]) for d in deps]

    return pd.DataFrame({
        'flight_id': [f"6E-{100 + i}" for i in range(n_flights)],
        'departure_base': deps,
        'arrival_base': arrs,
        'duration_hours': np.random.uniform(1.5, 3.5, n_flights).round(1)
    })