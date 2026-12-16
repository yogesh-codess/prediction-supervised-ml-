"""Reproducible study-hours regression on the original teaching dataset."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def load_data(path):
    df = pd.read_csv(path)
    if list(df.columns) != ["Hours", "Scores"] or len(df) < 3:
        raise ValueError("Expected Hours and Scores with at least three rows")
    df = df.apply(pd.to_numeric, errors="raise")
    if not np.isfinite(df.to_numpy()).all() or not df.Hours.between(0,24).all() or not df.Scores.between(0,100).all():
        raise ValueError("Invalid hours or scores")
    if df.Hours.duplicated().any():
        raise ValueError("Repeated hours require grouped evaluation")
    return df

def evaluate(df):
    X, y = df[["Hours"]], df.Scores
    results = {}
    for name, model in [("linear", LinearRegression()), ("mean_baseline", DummyRegressor())]:
        p = cross_val_predict(model, X, y, cv=LeaveOneOut())
        results[name] = dict(mae=float(mean_absolute_error(y,p)), rmse=float(np.sqrt(mean_squared_error(y,p))), r2=float(r2_score(y,p)))
    return {"rows":len(df), "evaluation":"leave-one-out pooled predictions", "models":results}

def predict(df, hours):
    if not np.isfinite(hours) or not df.Hours.min() <= hours <= df.Hours.max():
        raise ValueError("Hours must be within the observed range")
    model = LinearRegression().fit(df[["Hours"]], df.Scores)
    return float(model.predict(pd.DataFrame({"Hours":[hours]}))[0])

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(Path(__file__).with_name("data.csv")))
    parser.add_argument("--hours", type=float)
    args = parser.parse_args()
    df = load_data(args.data)
    report = evaluate(df)
    if args.hours is not None:
        report["example_prediction"] = predict(df,args.hours)
    print(json.dumps(report,indent=2))
