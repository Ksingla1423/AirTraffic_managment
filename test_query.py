import argparse
import pandas as pd
import joblib
from datetime import datetime, timedelta

def load_model_any(path):
    try:
        import joblib
        return joblib.load(path)
    except Exception:
        import pickle
        with open(path, "rb") as f:
            return pickle.load(f)

def load_context(features_csv):
    df = pd.read_csv(features_csv, parse_dates=["slot_15min","scheduled_dep"], low_memory=False)
    ctx = {"df": df}
    ctx["min_slot"] = df["slot_15min"].min()
    ctx["airline_avgs"] = df.groupby("airline")[["airline_avg_dep_delay","airline_avg_arr_delay"]].mean()
    ctx["traffic_map"] = df.groupby("slot_15min")["traffic_density"].mean()
    ctx["runway_util_map"] = df.groupby(["slot_15min","runway"])["runway_utilization"].mean()
    ctx["global_traffic_mean"] = float(df["traffic_density"].mean())
    ctx["global_runway_util_mean"] = float(df["runway_utilization"].mean())
    ctx["global_air_dep_mean"] = float(df["airline_avg_dep_delay"].mean())
    ctx["global_air_arr_mean"] = float(df["airline_avg_arr_delay"].mean())
    ctx["runways"] = sorted(df["runway"].dropna().unique().tolist()) if "runway" in df.columns else ["RWY-09/27","RWY-14/32"]
    return ctx

def time_features_from_dt(dt):
    slot_15min = pd.to_datetime(dt).floor("15min")
    day = slot_15min.day_name()
    hr = int(slot_15min.hour)
    if 0 <= hr < 6: period = "Night"
    elif 6 <= hr < 12: period = "Morning"
    elif 12 <= hr < 18: period = "Afternoon"
    else: period = "Evening"
    return slot_15min, day, hr, period

def build_feature_row(ctx, airline, runway, slot_15min):
    min_slot = ctx["min_slot"]
    slot_index = int((slot_15min - min_slot) / pd.Timedelta(minutes=15))
    td = float(ctx["traffic_map"].get(slot_15min, ctx["global_traffic_mean"]))
    ru = float(ctx["runway_util_map"].get((slot_15min, runway), ctx["global_runway_util_mean"]))
    if airline in ctx["airline_avgs"].index:
        a_dep = float(ctx["airline_avgs"].loc[airline, "airline_avg_dep_delay"])
        a_arr = float(ctx["airline_avgs"].loc[airline, "airline_avg_arr_delay"])
    else:
        a_dep = ctx["global_air_dep_mean"]
        a_arr = ctx["global_air_arr_mean"]
    slot_15min, day, hr, period = time_features_from_dt(slot_15min)
    return pd.DataFrame([{
        "airline": airline,
        "runway": runway,
        "traffic_density": td,
        "runway_utilization": ru,
        "airline_avg_dep_delay": a_dep,
        "airline_avg_arr_delay": a_arr,
        "day_of_week": day,
        "hour": hr,
        "time_period": period,
        "slot_index": slot_index
    }])

def find_best_slot(ctx, dep_model, arr_model, airline, target_time, window_min=60):
    """Find the best slot for a flight within a time window"""
    if target_time is None:
        target_time = pd.Timestamp.now()
    
    base_slot = pd.to_datetime(target_time).floor("15min")
    steps = int(max(1, window_min // 15))
    
    if airline is None:
        airline = ctx["df"]["airline"].value_counts().idxmax()
    
    candidates = []
    for delta in range(-steps, steps+1):
        cand_slot = base_slot + pd.Timedelta(minutes=15*delta)
        for runway in ctx["runways"]:
            X = build_feature_row(ctx, airline, runway, cand_slot)
            dep_pred = float(dep_model.predict(X)[0])
            arr_pred = float(arr_model.predict(X)[0])
            candidates.append({
                "airline": airline,
                "runway": runway,
                "slot": cand_slot,
                "pred_dep_delay": round(dep_pred, 2),
                "pred_arr_delay": round(arr_pred, 2)
            })
    
    # Sort by departure delay, then arrival delay
    candidates_df = pd.DataFrame(candidates).sort_values(["pred_dep_delay", "pred_arr_delay"])
    return candidates_df.iloc[0].to_dict(), candidates_df

def main():
    parser = argparse.ArgumentParser(description="Simple flight slot recommendation system")
    parser.add_argument("--features_csv", default="synthetic_flight_data_mumbai_features.csv")
    parser.add_argument("--dep_model", default="rf_dep_delay_model.pkl")
    parser.add_argument("--arr_model", default="rf_arr_delay_model.pkl")
    parser.add_argument("--airline", default="IndiGo", help="Airline name")
    parser.add_argument("--time", default="09:00", help="Target time (HH:MM)")
    parser.add_argument("--window", type=int, default=60, help="Search window in minutes")
    
    args = parser.parse_args()
    
    print("🚀 Flight Slot Recommendation System")
    print("=" * 50)
    
    # Load context and models
    print("📊 Loading flight data and models...")
    ctx = load_context(args.features_csv)
    dep_model = load_model_any(args.dep_model)
    arr_model = load_model_any(args.arr_model)
    
    # Parse target time
    target_time = pd.Timestamp.now().replace(hour=int(args.time.split(":")[0]), minute=int(args.time.split(":")[1]))
    
    print(f"🔍 Finding best slot for {args.airline} around {target_time.strftime('%H:%M')}")
    print(f"⏰ Search window: ±{args.window} minutes")
    
    # Find best slot
    best_slot, all_candidates = find_best_slot(ctx, dep_model, arr_model, args.airline, target_time, args.window)
    
    print(f"\n✅ RECOMMENDATION:")
    print(f"   Airline: {best_slot['airline']}")
    print(f"   Time Slot: {best_slot['slot']}")
    print(f"   Runway: {best_slot['runway']}")
    print(f"   Predicted Departure Delay: {best_slot['pred_dep_delay']} minutes")
    print(f"   Predicted Arrival Delay: {best_slot['pred_arr_delay']} minutes")
    
    print(f"\n📋 Top 5 alternatives:")
    for i, (_, row) in enumerate(all_candidates.head(5).iterrows()):
        print(f"   {i+1}. {row['slot'].strftime('%H:%M')} on {row['runway']} → Dep: {row['pred_dep_delay']}min, Arr: {row['pred_arr_delay']}min")

if __name__ == "__main__":
    main()
