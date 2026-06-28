"""
CIS 9660 - NYC Motor Vehicle Collision Fatality Model

Runs a logistic regression model on the cleaned crash dataset to test whether
Ford vehicles are associated with higher odds of fatal crash outcomes after
controlling for car age, occupants, driver gender, and vehicle category.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split


DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "clean_data.csv"

MODEL_COLUMNS = [
    "WHETHER_PERSON_KILLED",
    "WHETHER_FORD",
    "CAR_AGE",
    "VEHICLE_OCCUPANTS",
    "WHETHER_MALE",
    "WHETER_CAR/SUV",
]


def load_model_data(path: Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Load cleaned crash data and return dataframe, target, and model features."""
    df = pd.read_csv(path)
    df = df[MODEL_COLUMNS].dropna(subset=MODEL_COLUMNS)

    y = df["WHETHER_PERSON_KILLED"]
    X = df[
        [
            "WHETHER_FORD",
            "CAR_AGE",
            "VEHICLE_OCCUPANTS",
            "WHETHER_MALE",
            "WHETER_CAR/SUV",
        ]
    ]
    return df, y, X


def run_model() -> None:
    df, y, X = load_model_data()

    print("=== DATASET SUMMARY ===")
    print(f"Records used: {len(df):,}")
    print(f"Fatal crashes: {int(y.sum()):,}")
    print(f"Fatality rate: {y.mean() * 100:.4f}%")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    clf = LogisticRegression(max_iter=200)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    print("\n=== SKLEARN METRICS ===")
    print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
    print("ROC-AUC:", round(roc_auc_score(y_test, y_prob), 4))

    X_sm = sm.add_constant(X).astype(float)
    y_sm = y.astype(float)

    logit_model = sm.Logit(y_sm, X_sm)
    logit_res = logit_model.fit()

    print("\n=== STATSMODELS SUMMARY ===")
    print(logit_res.summary2())

    print("\n=== ODDS RATIOS ===")
    print(np.exp(logit_res.params))


if __name__ == "__main__":
    run_model()
