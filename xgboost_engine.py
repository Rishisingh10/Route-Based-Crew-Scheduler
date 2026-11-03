import numpy as np
import pandas as pd
import shap
import xgboost as xgb
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "xgb_model.json"
DATA_PATH = BASE_DIR / "crew_fatigue_data.csv"
SHAP_SUMMARY_PATH = BASE_DIR / "shap_summary.png"
SHAP_BAR_PATH = BASE_DIR / "shap_bar.png"
SHAP_VALUES_PATH = BASE_DIR / "shap_values.csv"
IMPORTANCE_PATH = BASE_DIR / "shap_feature_importance.csv"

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
        "base_station": rng.choice(
            ["DEL", "BOM", "BLR", "HYD"],
            n_crew,
        ),
        "role": rng.choice(
            ["Captain", "First_Officer"],
            n_crew,
        ),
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
        "n_estimators": [100, 200],
        "max_depth": [3, 5],
        "learning_rate": [0.05, 0.1],
    }

    search = GridSearchCV(
        estimator=xgb.XGBClassifier(
            random_state=42,
            eval_metric="logloss",
            n_jobs=1,
            tree_method="hist",
        ),
        param_grid=param_grid,
        cv=3,
        scoring="recall",
        n_jobs=1,
        verbose=1,
        error_score="raise",
    )

    search.fit(X_train, y_train)

    print("\nBest XGBoost Parameters")
    print(search.best_params_)

    print(
        f"Best Cross-Validation Recall: "
        f"{search.best_score_:.4f}"
    )

    return search.best_estimator_


def evaluate_thresholds(clf, X_test, y_test):
    probabilities = clf.predict_proba(X_test)[:, 1]

    print("\nThreshold Comparison")
    print("-" * 55)
    print(
        f"{'Threshold':<12}"
        f"{'Precision':<12}"
        f"{'Recall':<12}"
        f"{'F1-score':<12}"
    )

    results = []

    for threshold in [0.3, 0.4, 0.5, 0.6]:
        predictions = (probabilities >= threshold).astype(int)

        precision = precision_score(
            y_test,
            predictions,
            zero_division=0,
        )

        recall = recall_score(
            y_test,
            predictions,
            zero_division=0,
        )

        f1 = f1_score(
            y_test,
            predictions,
            zero_division=0,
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

    pd.DataFrame(results).to_csv(
        BASE_DIR / "threshold_results.csv",
        index=False,
    )

    return results


def run_shap(clf, X_train, X_test):
    X_background = X_train.sample(
        n=min(50, len(X_train)),
        random_state=42,
    )

    X_explain = X_test.sample(
        n=min(100, len(X_test)),
        random_state=42,
    )

    print("\nRunning SHAP analysis...")

    explainer = shap.Explainer(
        clf.predict_proba,
        X_background,
        algorithm="permutation",
    )

    shap_values = explainer(
        X_explain,
        max_evals=100,
    )

    values = shap_values.values

    if values.ndim == 3:
        values = values[:, :, 1]

    if values.ndim != 2:
        raise ValueError(
            f"Unexpected SHAP output shape: {values.shape}"
        )

    if values.shape != X_explain.shape:
        raise ValueError(
            f"SHAP shape {values.shape} does not match "
            f"feature data shape {X_explain.shape}"
        )

    shap_df = pd.DataFrame(
        values,
        columns=X_explain.columns,
        index=X_explain.index,
    )

    shap_df.to_csv(
        SHAP_VALUES_PATH,
        index=True,
    )

    importance_df = pd.DataFrame({
        "Feature": X_explain.columns,
        "Mean_Absolute_SHAP": np.abs(values).mean(axis=0),
    }).sort_values(
        "Mean_Absolute_SHAP",
        ascending=False,
    )

    importance_df.to_csv(
        IMPORTANCE_PATH,
        index=False,
    )

    plt.figure()

    shap.summary_plot(
        values,
        X_explain,
        show=False,
    )

    plt.savefig(
        SHAP_SUMMARY_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    plt.figure()

    shap.summary_plot(
        values,
        X_explain,
        plot_type="bar",
        show=False,
    )

    plt.savefig(
        SHAP_BAR_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print("\nSHAP Feature Importance")
    print(importance_df)

    return explainer, shap_values


def prep_ml():
    crew_df = generate_crew_data()

    crew_df.to_csv(
        DATA_PATH,
        index=False,
    )

    X = crew_df[FEATURES]
    y = crew_df["unfit_for_duty"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    print("\nTraining and tuning XGBoost...")

    clf = tune_model(X_train, y_train)

    y_pred = clf.predict(X_test)

    print("\nFinal Test Evaluation")
    print("-" * 55)

    print(
        f"Accuracy  : "
        f"{accuracy_score(y_test, y_pred):.4f}"
    )

    print(
        f"Precision : "
        f"{precision_score(y_test, y_pred, zero_division=0):.4f}"
    )

    print(
        f"Recall   : "
        f"{recall_score(y_test, y_pred, zero_division=0):.4f}"
    )

    print(
        f"F1-score : "
        f"{f1_score(y_test, y_pred, zero_division=0):.4f}"
    )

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

    evaluate_thresholds(
        clf,
        X_test,
        y_test,
    )

    clf.save_model(str(MODEL_PATH))

    crew_df["fatigue_probability"] = clf.predict_proba(X)[:, 1]

    crew_df["ml_flag"] = (
        crew_df["fatigue_probability"] >= 0.5
    ).astype(int)

    print("\nSample Crew Predictions")

    print(
        crew_df[
            [
                "crew_id",
                "role",
                "fatigue_probability",
                "ml_flag",
            ]
        ].head(10).to_string(index=False)
    )

    explainer, shap_values = run_shap(
        clf,
        X_train,
        X_test,
    )

    print("\nModel saved:", MODEL_PATH)
    print("Dataset saved:", DATA_PATH)
    print("SHAP summary saved:", SHAP_SUMMARY_PATH)
    print("SHAP bar plot saved:", SHAP_BAR_PATH)
    print("SHAP values saved:", SHAP_VALUES_PATH)
    print("SHAP importance saved:", IMPORTANCE_PATH)

    return crew_df, clf, FEATURES, explainer


def get_flights(n_flights=100):
    rng = np.random.default_rng(42)

    airports = [
        "DEL",
        "BOM",
        "BLR",
        "HYD",
        "MAA",
        "CCU",
    ]

    flights_df = pd.DataFrame({
        "flight_id": [
            f"FL-{i:04d}" for i in range(n_flights)
        ],
        "origin": rng.choice(airports, n_flights),
        "destination": rng.choice(airports, n_flights),
        "required_role": rng.choice(
            ["Captain", "First_Officer"],
            n_flights,
        ),
        "flight_hours": rng.integers(1, 7, n_flights),
        "departure_hour": rng.integers(0, 24, n_flights),
    })

    same_airport = (
        flights_df["origin"] == flights_df["destination"]
    )

    for index in flights_df.index[same_airport]:
        origin = flights_df.loc[index, "origin"]

        alternatives = [
            airport
            for airport in airports
            if airport != origin
        ]

        flights_df.loc[index, "destination"] = rng.choice(
            alternatives
        )

    return flights_df


if __name__ == "__main__":
    crew_df, clf, FEATURES, explainer = prep_ml()