import argparse
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

def main():
    ap = argparse.ArgumentParser(description="Train delay models from engineered features CSV.")
    ap.add_argument("--features_csv", default="synthetic_flight_data_mumbai_features.csv")
    ap.add_argument("--dep_model_out", default="rf_dep_delay_model.pkl")
    ap.add_argument("--arr_model_out", default="rf_arr_delay_model.pkl")
    ap.add_argument("--metrics_out", default="model_metrics.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.features_csv, parse_dates=["scheduled_dep", "slot_15min"])

    # slot index
    df["slot_index"] = ((df["slot_15min"] - df["slot_15min"].min()) / pd.Timedelta(minutes=15)).astype(int)

    X = df[["airline","runway","traffic_density","runway_utilization",
            "airline_avg_dep_delay","airline_avg_arr_delay","day_of_week","hour","time_period","slot_index"]].copy()
    y_dep = df["dep_delay"]
    y_arr = df["arr_delay"]

    # temporal split
    df_sorted = df.sort_values("scheduled_dep")
    split_idx = int(0.8 * len(df_sorted))
    train_idx = df_sorted.index[:split_idx]
    test_idx = df_sorted.index[split_idx:]

    X_train, X_test = X.loc[train_idx], X.loc[test_idx]
    y_dep_train, y_dep_test = y_dep.loc[train_idx], y_dep.loc[test_idx]
    y_arr_train, y_arr_test = y_arr.loc[train_idx], y_arr.loc[test_idx]

    categorical = ["airline","runway","day_of_week","time_period"]
    numeric = ["traffic_density","runway_utilization","airline_avg_dep_delay","airline_avg_arr_delay","hour","slot_index"]

    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("num", "passthrough", numeric),
    ])

    rf_dep = Pipeline([("prep", preprocessor), ("model", RandomForestRegressor(n_estimators=200, random_state=42))])
    rf_arr = Pipeline([("prep", preprocessor), ("model", RandomForestRegressor(n_estimators=200, random_state=42))])

    rf_dep.fit(X_train, y_dep_train)
    rf_arr.fit(X_train, y_arr_train)

    pred_dep = rf_dep.predict(X_test)
    pred_arr = rf_arr.predict(X_test)

    def metrics(y_true, y_pred):
        return {
            "MAE_min": mean_absolute_error(y_true, y_pred),
            "RMSE_min": mean_squared_error(y_true, y_pred) ** 0.5,
            "R2": r2_score(y_true, y_pred),
        }

    out = pd.DataFrame([
        dict(target="dep_delay", **metrics(y_dep_test, pred_dep)),
        dict(target="arr_delay", **metrics(y_arr_test, pred_arr)),
    ])
    out.to_csv(args.metrics_out, index=False)

    joblib.dump(rf_dep, args.dep_model_out)
    joblib.dump(rf_arr, args.arr_model_out)

    print("Saved models and metrics:")
    print(args.dep_model_out)
    print(args.arr_model_out)
    print(args.metrics_out)

if __name__ == "__main__":
    main()
