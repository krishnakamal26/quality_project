"""Everything in one file: clean, show silica, train, test and compare."""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

TARGET = "% Silica Concentrate"
LAB_DELAY = 2  # hours before a lab result is known (check this for your report)
df = pd.read_csv("MiningProcess_Flotation_Plant_Database.csv",
                 decimal=",", parse_dates=["date"]).sort_values("date", kind="stable")
sensors = [c for c in df.columns if c != "date"]
print("Rows:", len(df), "| missing values:", int(df.isna().sum().sum()))

# 1. Impossible values become missing
for c in sensors:
    bad = df[c] < 0
    if c.startswith("%"):
        bad |= df[c] > 100
    if c == "Ore Pulp pH":
        bad |= df[c] > 14
    if bad.any():
        print("Impossible values in", c, ":", int(bad.sum()))
        df.loc[bad, c] = np.nan

# 2. Silica that changes within one hour was probably filled in, not measured
changing = df.groupby("date")[TARGET].transform("nunique") > 1
print("Hours with changing silica (removed as targets):",
      df.loc[changing, "date"].nunique())
df.loc[changing, TARGET] = np.nan

# 3. Limit extreme sensor values, using only the earlier 80% to set limits
cut_date = df["date"].drop_duplicates().quantile(0.8, interpolation="lower")
process = [c for c in sensors if not c.endswith("Concentrate")]
train = df.loc[df["date"] <= cut_date, process]
low, high = train.quantile(0.001), train.quantile(0.999)
print("Extreme values limited:",
      int((df[process].lt(low) | df[process].gt(high)).sum().sum()))
df[process] = df[process].clip(low, high, axis=1)

# 4. Report sensors stuck at one value for a whole hour (not removed)
stuck = (df.groupby("date")[process].nunique() == 1).sum()
stuck = stuck[[c for c in process if "Column" in c]]
print("Hours with a flat column sensor:\n", stuck[stuck > 0].to_string())


# 5. Show silica
silica = df.groupby("date")[TARGET].mean()
print(silica.head(15))
print(silica.describe())

# 6. Features, training and testing
# One row per clock hour; missing hours stay empty so "1 hour ago" is correct
hourly = df.groupby("date").mean().resample("h").mean()
process = hourly.drop(columns=[TARGET, "% Iron Concentrate"])

# Current readings plus readings from 1, 2 and 3 hours earlier
base = pd.concat([process] + [process.shift(h).add_suffix(f" ({h}h ago)")
                              for h in (1, 2, 3)], axis=1)
# Past lab results that would already be known at prediction time
lab = pd.DataFrame({f"silica {h}h ago": hourly[TARGET].shift(h)
                    for h in (LAB_DELAY, LAB_DELAY + 1)})

# Both feature sets use exactly the same rows, so the comparison is fair
full = pd.concat([base, lab, hourly[TARGET]], axis=1).dropna()
y = full[TARGET]
cut = int(len(full) * 0.8)

models = {
    "Linear Regression": (LinearRegression(), {}),
    "Baseline (average)": (DummyRegressor(), {}),
    "Ridge (linear)": (make_pipeline(StandardScaler(), Ridge()),
                       {"ridge__alpha": [1, 10, 100, 1000]}),
    "Decision Tree": (DecisionTreeRegressor(random_state=42),
                      {"max_depth": [3, 5, 8], "min_samples_leaf": [10, 30, 80]}),
    "SVR": (make_pipeline(StandardScaler(), SVR()),
            {"svr__C": [0.3, 1, 3], "svr__gamma": [0.003, 0.01, "scale"]}),
    "Random Forest": (RandomForestRegressor(n_estimators=300, random_state=42),
                      {"min_samples_leaf": [5, 20], "max_features": [0.3, 0.7]}),
}

print("Training hours:", cut, "| Testing hours:", len(full) - cut)
rows = []
preds = {}
sets = {"process only": list(base.columns),
        "process + past lab": list(base.columns) + list(lab.columns)}
for set_name, cols in sets.items():
    X = full[cols]
    for name, (model, grid) in models.items():
        search = GridSearchCV(model, grid, cv=TimeSeriesSplit(4, gap=3),
                              scoring="neg_mean_absolute_error", n_jobs=-1)
        pred = search.fit(X[:cut], y[:cut]).predict(X[cut:])
        if set_name == "process + past lab" and not name.startswith("Baseline"):
            preds[name] = pd.Series(pred, index=y[cut:].index)
        rows.append({"inputs": set_name, "model": name,
                     "MAE": mean_absolute_error(y[cut:], pred),
                     "RMSE": mean_squared_error(y[cut:], pred) ** 0.5,
                     "R2": r2_score(y[cut:], pred),
                     "train_R2": r2_score(y[:cut], search.predict(X[:cut]))})
        # print("done:", set_name, "-", name, flush=True)

result = pd.DataFrame(rows).round(3)
result.to_csv("results.csv", index=False)

# 7. Actual vs predicted iron and silica on the test hours (Random Forest)
tables = []
for col, short in [("% Iron Concentrate", "iron"), (TARGET, "silica")]:
    past = pd.DataFrame({f"{short} {h}h ago": hourly[col].shift(h)
                         for h in (LAB_DELAY, LAB_DELAY + 1)})
    data = pd.concat([base, past, hourly[col]], axis=1).dropna()
    split = int(len(data) * 0.8)
    X_all, y_all = data.drop(columns=col), data[col]
    forest = RandomForestRegressor(n_estimators=300, min_samples_leaf=5,
                                   max_features=0.3, random_state=42, n_jobs=-1)
    forest.fit(X_all[:split], y_all[:split])
    pred = pd.Series(forest.predict(X_all[split:]), index=y_all[split:].index)
    tables.append(pd.DataFrame({f"actual_{short}": y_all[split:],
                                f"predicted_{short}": pred}))

compare = pd.concat(tables, axis=1).dropna().round(2)
print(compare.head(15).to_string())
compare.to_csv("predictions.csv")

# 8. Silica: actual vs each model's prediction (process + past lab)
all_models = pd.DataFrame({"actual": y[cut:], **preds}).round(2)
all_models = all_models.rename(columns={"Linear Regression": "Linear",
    "Ridge (linear)": "Ridge", "Decision Tree": "Tree", "Random Forest": "Forest"})
print("\nSilica %: actual vs predicted by each model")
print(all_models.drop(columns="Ridge").head(15).to_string())
all_models.to_csv("all_model_predictions.csv")
