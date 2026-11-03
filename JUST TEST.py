
import numpy as np
import shap
import xgboost as xgb

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

X, y = make_classification(
    n_samples=500,
    n_features=5,
    random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, random_state=42
)

model = xgb.XGBClassifier(
    random_state=42,
    eval_metric="logloss"
)

model.fit(X_train, y_train)

explainer = shap.Explainer(
    model.predict_proba,
    X_train[:50],
    algorithm="permutation"
)

values = explainer(
    X_test[:10],
    max_evals=100
)

print("SHAP worked!")
print(values.shape)
