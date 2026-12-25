import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
try:
    from xgboost import XGBClassifier, XGBRegressor
except ImportError:
    XGBClassifier = None
    print('XGBoost not installed: skipping it')
from common import CAT, NUM, RAW, RISK, add_features

TRAIN_ROWS = 150_000  # sample so all algorithms run on a laptop

df = pd.read_csv("indian_railways_preprocessed.csv")
# EDA summary
eda = {"rows": len(df), "columns": df.shape[1], "duplicates": int(df.duplicated("journey_id").sum()),
       "delayed_pct": round(df.is_delayed.mean() * 100, 1),
       "average_delay": round(df.delay_minutes.mean(), 1),
       "missing_pct": (df.isna().mean().loc[lambda s: s > 0] * 100).round(1).to_dict()}

# Small files for the app
df.groupby(["year", "month", "season", "zone", "train_type"]).agg(
    journeys=("is_delayed", "size"), delayed=("is_delayed", "sum"),
    minutes=("delay_minutes", "sum")).reset_index().to_csv("analytics.csv", index=False)
df.sample(5000, random_state=42).to_csv("sample.csv", index=False)
mode = lambda key, col: {str(k): v for k, v in df.groupby(key)[col].first().to_dict().items()}
options = {"choices": {c: sorted(df[c].unique()) for c in CAT},
           "defaults": df[RAW].median().to_dict(),
           "season": mode("month", "season"),
           "peak": {k: int(v) for k, v in mode("departure_hour", "is_peak_hour").items()}}

# Preprocessing and feature engineering
df = add_features(df)
df["risk"] = pd.cut(df.delay_minutes, [-1, 14, 120, np.inf], labels=False)
train = df[df.year <= 2022].sample(TRAIN_ROWS, random_state=42)
valid, test = df[df.year == 2023], df[df.year == 2024]
X = CAT + NUM

def pipe(model, linear=False):
    if linear:
        prep = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), CAT),
                                  ("n", StandardScaler(), NUM)])
    else:
        prep = ColumnTransformer([("c", OrdinalEncoder(handle_unknown="use_encoded_value",
                                                       unknown_value=-1), CAT),
                                  ("n", "passthrough", NUM)])
    return make_pipeline(prep, model)

forest = dict(n_estimators=30, max_depth=14, min_samples_leaf=20, n_jobs=-1, random_state=42)
boost = dict(n_estimators=200, max_depth=6, learning_rate=0.08, random_state=42)

def classifiers():
    return {"Baseline": pipe(DummyClassifier()),
            "Logistic Regression": pipe(LogisticRegression(max_iter=1000), True),
            "Random Forest": pipe(RandomForestClassifier(**forest)),
            "HistGradientBoosting": pipe(HistGradientBoostingClassifier(random_state=42)),
            **({"XGBoost": pipe(XGBClassifier(**boost))} if XGBClassifier else {})}

regressors = {"Baseline": pipe(DummyRegressor()),
              "Linear Regression": pipe(LinearRegression(), True),
              "Random Forest": pipe(RandomForestRegressor(**forest)),
              "HistGradientBoosting": pipe(HistGradientBoostingRegressor(random_state=42)),
              **({"XGBoost": pipe(XGBRegressor(**boost))} if XGBClassifier else {})}

results = {"eda": eda, "train_rows": TRAIN_ROWS, "best": {}, "confusion": {}}
tasks = [("delay", "is_delayed", classifiers()), ("risk", "risk", classifiers()),
         ("duration", "delay_minutes", regressors)]
for task, target, models in tasks:
    rows, scores = [], {}
    for name, model in models.items():
        model.fit(train[X], train[target])
        v, p = model.predict(valid[X]), model.predict(test[X])
        y = test[target]
        if task == "duration":
            scores[name] = -mean_squared_error(valid[target], v)
            rows.append({"Model": name, "RMSE": mean_squared_error(y, p) ** 0.5,
                         "R2": r2_score(y, p), "MAE": mean_absolute_error(y, p)})
        else:
            avg = "binary" if task == "delay" else "macro"
            scores[name] = f1_score(valid[target], v, average="macro")
            rows.append({"Model": name, "Accuracy": accuracy_score(y, p),
                         "Precision": precision_score(y, p, average=avg, zero_division=0),
                         "Recall": recall_score(y, p, average=avg),
                         "F1": f1_score(y, p, average=avg)})
    best = max(scores, key=scores.get)  # chosen on 2023, reported on 2024
    results[task], results["best"][task] = rows, best
    joblib.dump(models[best], f"{task}.pkl", compress=3)
    if task != "duration":
        results["confusion"][task] = confusion_matrix(test[target], models[best].predict(test[X])).tolist()
    print(task, best, pd.DataFrame(rows).round(4).to_string(index=False), sep="\n")

# How much does the route history feature matter?
cols = [c for c in X if c != "route_historical_ontime_pct"]
m = make_pipeline(ColumnTransformer([("c", OrdinalEncoder(), CAT),
                                     ("n", "passthrough", [c for c in NUM if c in cols])]),
                  HistGradientBoostingClassifier(random_state=42))
m.fit(train[cols], train.is_delayed)
results["accuracy_without_route_history"] = accuracy_score(test.is_delayed, m.predict(test[cols]))
print("without history", results["accuracy_without_route_history"])
json.dump(options, open("options.json", "w"))
json.dump(results, open("results.json", "w"), indent=2)
