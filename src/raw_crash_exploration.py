"""
Raw NYC crash data exploration and simple Ford fatality model.

This script uses the original crash CSV, detects key columns, creates cleaned
features, prints descriptive summaries, and fits a basic logistic regression.
"""

from pathlib import Path
import re

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split


CSV_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "motor_vehicle_collisions_crashes.csv"


def normalize(value: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(value).upper())


def find_col(cols_norm_map: dict[str, str], *candidates: str) -> str | None:
    for candidate in candidates:
        candidate_norm = normalize(candidate)
        for normalized, original in cols_norm_map.items():
            if candidate_norm in normalized:
                return original
    return None


def main() -> None:
    df = pd.read_csv(CSV_PATH, low_memory=False)
    cols_norm_map = {normalize(col): col for col in df.columns}

    col_time = find_col(cols_norm_map, "CRASH TIME", "TIME", "CRASH_TIME")
    col_type = find_col(cols_norm_map, "VEHICLE TYPE", "VEHICLE_TYPE")
    col_make = find_col(cols_norm_map, "VEHICLE MAKE", "VEHICLE_MAKE")
    col_factor = find_col(
        cols_norm_map,
        "CONTRIBUTING FACTOR 1",
        "CONTRIBUTING FACTOR VEHICLE 1",
        "CONTRIBUTING FACTOR",
    )
    col_injured = find_col(cols_norm_map, "NUMBER OF PERSONS INJURED", "NUMBER_OF_PERSONS_INJURED")
    col_killed = find_col(cols_norm_map, "NUMBER OF PERSONS KILLED", "NUMBER_OF_PERSONS_KILLED")

    print("Detected columns:")
    print("  CRASH TIME ->", col_time)
    print("  VEHICLE TYPE ->", col_type)
    print("  VEHICLE MAKE ->", col_make)
    print("  CONTRIBUTING FACTOR ->", col_factor)
    print("  PERSONS INJURED ->", col_injured)
    print("  PERSONS KILLED ->", col_killed)

    keep = [col for col in [col_time, col_type, col_make, col_factor, col_injured, col_killed] if col]
    df = df[keep].copy()

    rename_map = {}
    if col_time:
        rename_map[col_time] = "crash_time"
    if col_type:
        rename_map[col_type] = "vehicle_type"
    if col_make:
        rename_map[col_make] = "make"
    if col_factor:
        rename_map[col_factor] = "factor"
    if col_injured:
        rename_map[col_injured] = "injured"
    if col_killed:
        rename_map[col_killed] = "killed"
    df.rename(columns=rename_map, inplace=True)

    for col in ["vehicle_type", "make", "factor"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.upper().str.strip()

    df["injured"] = pd.to_numeric(df.get("injured", 0), errors="coerce").fillna(0)
    df["killed"] = pd.to_numeric(df.get("killed", 0), errors="coerce").fillna(0)
    df["fatal"] = (df["killed"] > 0).astype(int)
    df["is_ford"] = df["make"].str.contains(r"\bFORD\b", na=False).astype(int)

    if "crash_time" in df.columns:
        df["hour"] = pd.to_datetime(df["crash_time"], format="%H:%M", errors="coerce").dt.hour
        df = df.dropna(subset=["hour"])
        df["hour"] = df["hour"].astype(int)
        df["hour_bin"] = pd.cut(
            df["hour"], [-1, 5, 11, 16, 21, 23], labels=["00-05", "06-11", "12-16", "17-21", "22-23"]
        )

    if "vehicle_type" in df.columns:
        top_types = df["vehicle_type"].value_counts().head(10).index
        df.loc[~df["vehicle_type"].isin(top_types), "vehicle_type"] = "OTHER"

    print("\n=== SUMMARY ===")
    print("Total crashes:", len(df))
    print("Fatal crashes:", df["fatal"].sum())
    print("Percent fatal:", round(df["fatal"].mean() * 100, 4), "%")
    print("\nTop makes:\n", df["make"].value_counts().head(10))

    if "factor" in df.columns:
        print("\nTop factors:\n", df["factor"].value_counts().head(10))
    if "vehicle_type" in df.columns:
        print("\nTop vehicle types:\n", df["vehicle_type"].value_counts().head(10))

    ford_rate = df.loc[df["is_ford"] == 1, "fatal"].mean()
    nonford_rate = df.loc[df["is_ford"] == 0, "fatal"].mean()
    print("\nFord fatality rate:", round(ford_rate * 100, 4), "%")
    print("Non-Ford fatality rate:", round(nonford_rate * 100, 4), "%")

    features = ["is_ford"]
    if "vehicle_type" in df.columns:
        features.append("vehicle_type")
    if "hour_bin" in df.columns:
        features.append("hour_bin")

    X = pd.get_dummies(df[features], drop_first=True)
    y = df["fatal"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    clf = LogisticRegression(max_iter=200, class_weight="balanced")
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    print("\n=== SKLEARN MODEL RESULTS ===")
    print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
    print("ROC-AUC:", round(roc_auc_score(y_test, y_prob), 4))

    X_sm = sm.add_constant(X, has_constant="add").astype(float)
    y_sm = y.astype(float)
    logit_model = sm.Logit(y_sm, X_sm)
    logit_res = logit_model.fit(method="lbfgs", maxiter=100, disp=False)

    print("\n=== STATSMODELS LOGIT SUMMARY ===")
    print(logit_res.summary2())


if __name__ == "__main__":
    main()
