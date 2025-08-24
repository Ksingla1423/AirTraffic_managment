
import argparse
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from datetime import datetime

def load_context(features_csv):
    df = pd.read_csv(features_csv, parse_dates=["slot_15min", "scheduled_dep"])
    ctx = {}
    ctx["df"] = df
    ctx["min_slot"] = df["slot_15min"].min()
    # Airline averages
    grp = df.groupby("airline")[["airline_avg_dep_delay","airline_avg_arr_delay"]].mean()
    ctx["airline_avgs"] = grp
    # Slot-level traffic density
    ctx["traffic_map"] = df.groupby("slot_15min")["traffic_density"].mean()
    # Runway utilization per slot
    ctx["runway_util_map"] = df.groupby(["slot_15min","runway"])["runway_utilization"].mean()
    # Global fallbacks
    ctx["global_traffic_mean"] = float(df["traffic_density"].mean())
    ctx["global_runway_util_mean"] = float(df["runway_utilization"].mean())
    ctx["global_air_dep_mean"] = float(df["airline_avg_dep_delay"].mean())
    ctx["global_air_arr_mean"] = float(df["airline_avg_arr_delay"].mean())
    return ctx

def derive_time_features(scheduled_dep_str):
    # Accept many timestamp formats; try ISO first
    dt = pd.to_datetime(scheduled_dep_str)
    slot_15min = dt.floor("15min")
    day_of_week = slot_15min.day_name()
    hour = int(slot_15min.hour)
    # Period bins: [0,6) Night, [6,12) Morning, [12,18) Afternoon, [18,24) Evening
    if 0 <= hour < 6:
        period = "Night"
    elif 6 <= hour < 12:
        period = "Morning"
    elif 12 <= hour < 18:
        period = "Afternoon"
    else:
        period = "Evening"
    return slot_15min, day_of_week, hour, period

def build_feature_row(ctx, airline, runway, scheduled_dep_str):
    slot_15min, day_of_week, hour, period = derive_time_features(scheduled_dep_str)

    # slot_index aligned to training data's min slot
    slot_index = int((slot_15min - ctx["min_slot"]) / pd.Timedelta(minutes=15))

    # traffic density estimate
    traffic_density = float(ctx["traffic_map"].get(slot_15min, ctx["global_traffic_mean"]))

    # runway utilization estimate
    runway_utilization = float(ctx["runway_util_map"].get((slot_15min, runway), ctx["global_runway_util_mean"]))

    # airline averages
    if airline in ctx["airline_avgs"].index:
        airline_avg_dep_delay = float(ctx["airline_avgs"].loc[airline, "airline_avg_dep_delay"])
        airline_avg_arr_delay = float(ctx["airline_avgs"].loc[airline, "airline_avg_arr_delay"])
    else:
        airline_avg_dep_delay = ctx["global_air_dep_mean"]
        airline_avg_arr_delay = ctx["global_air_arr_mean"]

    row = {
        "airline": airline,
        "runway": runway,
        "traffic_density": traffic_density,
        "runway_utilization": runway_utilization,
        "airline_avg_dep_delay": airline_avg_dep_delay,
        "airline_avg_arr_delay": airline_avg_arr_delay,
        "day_of_week": day_of_week,
        "hour": hour,
        "time_period": period,
        "slot_index": slot_index
    }
    return pd.DataFrame([row])

def main():
    ap = argparse.ArgumentParser(description="Predict flight departure/arrival delay for a given airline/runway/time.")
    ap.add_argument("--features_csv", default="synthetic_flight_data_mumbai_features.csv", help="Engineered features CSV used for context.")
    ap.add_argument("--dep_model", default="rf_dep_delay_model.pkl", help="Path to trained departure delay model.")
    ap.add_argument("--arr_model", default="rf_arr_delay_model.pkl", help="Path to trained arrival delay model.")
    ap.add_argument("--airline", required=True, help="Airline name, e.g., 'IndiGo'")
    ap.add_argument("--runway", required=True, help="Runway id, e.g., 'RWY-09/27'")
    ap.add_argument("--scheduled_dep", required=True, help="Scheduled departure time (e.g., '2024-08-03 14:22')")
    ap.add_argument("--out", default="predicted_delay.json", help="Where to write predictions (JSON).")
    args = ap.parse_args()

    # Load
    ctx = load_context(args.features_csv)
    dep_model = joblib.load(args.dep_model)
    arr_model = joblib.load(args.arr_model)

    # Build row + predict
    X = build_feature_row(ctx, args.airline, args.runway, args.scheduled_dep)
    pred_dep = float(dep_model.predict(X)[0])
    pred_arr = float(arr_model.predict(X)[0])

    out = {
        "airline": args.airline,
        "runway": args.runway,
        "scheduled_dep": args.scheduled_dep,
        "pred_dep_delay_min": round(pred_dep, 2),
        "pred_arr_delay_min": round(pred_arr, 2),
    }

    # Save
    import json
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
