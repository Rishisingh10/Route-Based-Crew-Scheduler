
import numpy as np
import pandas as pd
import shap

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


FEATURES = [
    "flight_hours_7_days",
    "wocl_crossings_7_days",
    "consecutive_early_starts",
    "time_zones_crossed",
    "reported_sleep_quality",
]


def generate_crew_data(n_crew=2000):
    rng = np.random.default_rng(42)

    crew_df = pd.DataFrame({
        "crew_id": [f"PILOT-{i:04d}" for i in range(n_crew)],
        "base_station": rng.choice(["DEL", "BOM", "BLR", "HYD"], n_crew),
        "role": rng.choice(["Captain", "First_Officer"], n_crew),
        "flight_hours_7_days": rng.integers(0, 56, n_crew),
        "wocl_crossings_7_days": rng.integers(0, 6, n_crew),
        "consecutive_early_starts": rng.integers(0, 6, n_crew),
        "time_zones_crossed": rng.integers(0, 5, n_crew),
        "reported_sleep_quality": rng.integers(1, 6, n_crew),
    })

    crew_df["synthetic_fatigue_score"] = (
        crew_df["flight_hours_7_days"] * 0.7
        + crew_df["wocl_crossings_7_days"] * 5
        + crew_df["consecutive_early_starts"] * 4
        + crew_df["time_zones_crossed"] * 3
        + (5 - crew_df["reported_sleep_quality"]) * 8
    )

    crew_df["unfit_for_duty"] = (
        crew_df["synthetic_fatigue_score"] > 75
    ).astype(int)

    return crew_df


def tune_model(X_train, y_train):
    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [5, 7, 10, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
    }

    search = GridSearchCV(
        estimator=RandomForestClassifier(
            random_state=42,
            class_weight="balanced",
            n_jobs=1,
        ),
        param_grid=param_grid,
        cv=5,
        scoring="recall",
        n_jobs=-1,
        verbose=1,
    )

    search.fit(X_train, y_train)

    print("\nBest Parameters")
    print(search.best_params_)
    print(f"Best Cross-Validation Recall: {search.best_score_:.4f}")

    return search.best_estimator_


def evaluate_thresholds(clf, X_test, y_test):
    probabilities = clf.predict_proba(X_test)[:, 1]

    print("\nThreshold Comparison")
    print("-" * 55)
    print(f"{'Threshold':<12}{'Precision':<12}{'Recall':<12}{'F1-score':<12}")

    results = []

    for threshold in [0.3, 0.4, 0.5, 0.6]:
        predictions = (probabilities >= threshold).astype(int)

        precision = precision_score(
            y_test, predictions, zero_division=0
        )
        recall = recall_score(
            y_test, predictions, zero_division=0
        )
        f1 = f1_score(
            y_test, predictions, zero_division=0
        )

        results.append({
            "threshold": threshold,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })

        print(
            f"{threshold:<12.1f}"
            f"{precision:<12.4f}"
            f"{recall:<12.4f}"
            f"{f1:<12.4f}"
        )

    return results


def prep_ml():
    crew_df = generate_crew_data()

    X = crew_df[FEATURES]
    y = crew_df["unfit_for_duty"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    print("\nTraining and tuning Random Forest...")

    clf = tune_model(X_train, y_train)

    y_pred = clf.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, pos_label=1, zero_division=0
    )
    recall = recall_score(
        y_test, y_pred, pos_label=1, zero_division=0
    )
    f1 = f1_score(
        y_test, y_pred, pos_label=1, zero_division=0
    )

    print("\nFinal Test Evaluation")
    print("-" * 55)
    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")

    print("\nConfusion Matrix")
    print(confusion_matrix(y_test, y_pred, labels=[0, 1]))

    print("\nClassification Report")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["Fit", "Unfit"],
            zero_division=0,
        )
    )

    threshold_results = evaluate_thresholds(
        clf, X_test, y_test
    )

    selected_threshold = 0.5

    crew_df["fatigue_probability"] = clf.predict_proba(X)[:, 1]

    crew_df["ml_flag"] = (
        crew_df["fatigue_probability"] >= selected_threshold
    ).astype(int)

    explainer = shap.TreeExplainer(clf)

    print("\nSample Crew Predictions")
    print(
        crew_df[
            ["crew_id", "role", "fatigue_probability", "ml_flag"]
        ].head(10).to_string(index=False)
    )

    return crew_df, clf, FEATURES, explainer


def get_flights(n_flights=100):
    rng = np.random.default_rng(42)
    airports = ["DEL", "BOM", "BLR", "HYD", "MAA", "CCU"]

    flights_df = pd.DataFrame({
        "flight_id": [f"FL-{i:04d}" for i in range(n_flights)],
        "origin": rng.choice(airports, n_flights),
        "destination": rng.choice(airports, n_flights),
        "required_role": rng.choice(
            ["Captain", "First_Officer"], n_flights
        ),
        "flight_hours": rng.integers(1, 7, n_flights),
        "departure_hour": rng.integers(0, 24, n_flights),
    })

    for index in flights_df.index[
        flights_df["origin"] == flights_df["destination"]
    ]:
        origin = flights_df.loc[index, "origin"]
        alternatives = [
            airport for airport in airports if airport != origin
        ]
        flights_df.loc[index, "destination"] = rng.choice(alternatives)

    return flights_df


if __name__ == "__main__":
    crew_df, clf, FEATURES, explainer = prep_ml()
