
import argparse
import re
import sys
import json
import math
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dateutil import parser as dateparser

# Try both loaders so we can accept either .pkl or .joblib
def load_model_any(path):
    try:
        import joblib
        return joblib.load(path)
    except Exception:
        import pickle
        with open(path, "rb") as f:
            return pickle.load(f)

# ---------------- Core context helpers (reused from earlier phases) ----------------

def load_context(features_csv):
    df = pd.read_csv(features_csv, parse_dates=["slot_15min", "scheduled_dep"], low_memory=False)
    ctx = {"df": df}
    ctx["min_slot"] = df["slot_15min"].min()
    # Airline averages (fallbacks for unseen airlines)
    ctx["airline_avgs"] = df.groupby("airline")[["airline_avg_dep_delay", "airline_avg_arr_delay"]].mean()
    # Slot & runway stats
    ctx["traffic_map"] = df.groupby("slot_15min")["traffic_density"].mean()
    ctx["runway_util_map"] = df.groupby(["slot_15min","runway"])["runway_utilization"].mean()
    # Globals
    ctx["global_traffic_mean"] = float(df["traffic_density"].mean())
    ctx["global_runway_util_mean"] = float(df["runway_utilization"].mean())
    ctx["global_air_dep_mean"] = float(df["airline_avg_dep_delay"].mean())
    ctx["global_air_arr_mean"] = float(df["airline_avg_arr_delay"].mean())
    # Known runways (Mumbai two runways)
    if "runway" in df.columns:
        ctx["runways"] = sorted(df["runway"].dropna().unique().tolist())
    else:
        ctx["runways"] = ["RWY-09/27", "RWY-14/32"]
    return ctx

def time_features_from_dt(dt: pd.Timestamp):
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
        a_dep = ctx["global_air_dep_mean"]; a_arr = ctx["global_air_arr_mean"]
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

# ---------------- Simple NLP: intent & entity extraction ----------------

WEEKDAYS = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6
}

def parse_when(text: str, now=None):
    \"\"\"Parse 'tomorrow', 'monday 9 am', '9:20', 'today 18:00' etc. Return a pandas.Timestamp.\"\"\"
    text_low = text.lower().strip()
    now = pd.Timestamp.now() if now is None else pd.Timestamp(now)
    base = now

    # 'tomorrow' / 'today' / weekday words
    target_date = base.normalize()
    found_day = False
    for wd, idx in WEEKDAYS.items():
        if wd in text_low:
            # next occurrence of that weekday (including today if matches and later time)
            days_ahead = (idx - int(base.dayofweek)) % 7
            if days_ahead == 0:
                # keep today
                pass
            target_date = (base + pd.Timedelta(days=days_ahead)).normalize()
            found_day = True
            break

    if "tomorrow" in text_low:
        target_date = (base + pd.Timedelta(days=1)).normalize()
        found_day = True
    elif "today" in text_low and not found_day:
        target_date = base.normalize()
        found_day = True

    # time
    time_match = re.search(r"(\\d{1,2})(?::(\\d{2}))?\\s*(am|pm)?", text_low)
    hour = 9; minute = 0  # default 09:00
    if time_match:
        hour = int(time_match.group(1))
        minute = int(time_match.group(2)) if time_match.group(2) else 0
        ampm = time_match.group(3)
        if ampm == "pm" and hour < 12:
            hour += 12
        if ampm == "am" and hour == 12:
            hour = 0

    # combine
    dt = target_date + pd.Timedelta(hours=hour, minutes=minute)
    # If no weekday keyword and parsed time already passed today, push to next day
    if not found_day and dt < base:
        dt = dt + pd.Timedelta(days=1)
    return dt

def extract(text: str):
    t = text.lower().strip()

    # flight id like AI-101 / AI101 / 6E301 etc.
    m_flight = re.search(r\"\\b([a-z]{1,3}-?\\d{2,4})\\b\", t)
    flight_id = m_flight.group(1).upper() if m_flight else None

    # airline hint (optional) – crude: known Indian carriers
    airlines = [\"Air India\",\"IndiGo\",\"SpiceJet\",\"Vistara\",\"GoAir\",\"Akasa Air\"]
    airline_found = None
    for a in airlines:
        if a.lower() in t:
            airline_found = a
            break

    # day/time
    when = parse_when(t)

    # intent
    if \"best slot\" in t or \"suggest the best slot\" in t or \"recommend the best slot\" in t:
        intent = \"best_slot_for_flight\"
    elif \"busiest\" in t or \"most congested\" in t:
        intent = \"busiest_slots\"
    elif \"add a new flight\" in t or (\"add\" in t and \"new flight\" in t):
        intent = \"add_flight_and_suggest\"
    else:
        # fallback: try to guess
        if flight_id:
            intent = \"best_slot_for_flight\"
        else:
            intent = \"busiest_slots\"

    return {
        \"intent\": intent,
        \"flight_id\": flight_id,
        \"airline\": airline_found,
        \"when\": when
    }

# ---------------- Actions ----------------

def predict_best_slot(ctx, dep_model, arr_model, airline, when, window_slots=4):
    \"\"\"Search across +/- window_slots around 'when' and all runways. Return the lowest predicted delay assignment.\"\"\"
    # default airline if not provided: choose most frequent
    if airline is None:
        airline = ctx[\"df\"][\"airline\"].value_counts().idxmax()

    base_slot = when.floor(\"15min\")
    cands = []
    for delta in range(-window_slots, window_slots+1):
        cand_slot = base_slot + pd.Timedelta(minutes=15*delta)
        for runway in ctx[\"runways\"]:
            X = build_feature_row(ctx, airline, runway, cand_slot)
            dep_pred = float(dep_model.predict(X)[0])
            arr_pred = float(arr_model.predict(X)[0])
            cands.append({
                \"airline\": airline,
                \"runway\": runway,
                \"slot\": cand_slot,
                \"pred_dep_delay\": round(dep_pred, 2),
                \"pred_arr_delay\": round(arr_pred, 2)
            })
    cands_df = pd.DataFrame(cands).sort_values([\"pred_dep_delay\",\"pred_arr_delay\",\"slot\"]).reset_index(drop=True)
    best = cands_df.iloc[0].to_dict()
    best[\"candidates_checked\"] = len(cands_df)
    return best, cands_df

def busiest_slots(ctx, day_name=None, top_n=10):
    df = ctx[\"df\"][ [\"slot_15min\",\"traffic_density\"] ].copy()
    if day_name:
        day_name = day_name.capitalize()
        df = ctx[\"df\"][ctx[\"df\"][\"day_of_week\"] == day_name][[\"slot_15min\",\"traffic_density\"]].copy()
    grp = (df.groupby(\"slot_15min\")[\"traffic_density\"]
             .mean()
             .sort_values(ascending=False)
             .head(top_n))
    out = grp.reset_index().rename(columns={\"slot_15min\":\"slot\",\"traffic_density\":\"avg_traffic\"})
    return out

def handle_query(ctx, dep_model, arr_model, text):
    info = extract(text)
    intent = info[\"intent\"]
    when = info[\"when\"]
    airline = info[\"airline\"]
    flight_id = info[\"flight_id\"]

    if intent == \"best_slot_for_flight\":
        best, _ = predict_best_slot(ctx, dep_model, arr_model, airline, when, window_slots=4)
        msg = (f\"Best slot: {best['slot']} on {best['runway']} \"
               f\"→ predicted dep delay {best['pred_dep_delay']} min, \"
               f\"arr delay {best['pred_arr_delay']} min.\")
        if flight_id:
            msg = f\"Flight {flight_id}: \" + msg
        return {\"intent\": intent, \"answer\": msg, \"details\": best}

    elif intent == \"busiest_slots\":
        # derive day from text if present
        day_found = None
        for wd in WEEKDAYS:
            if wd in text.lower():
                day_found = wd.capitalize()
                break
        slots = busiest_slots(ctx, day_found, top_n=10)
        rows = [
            f\"{i+1}. {r['slot']} → avg traffic ~{int(r['avg_traffic'])} flights\"
            for i, r in slots.iterrows()
        ]
        day_part = f\" on {day_found}\" if day_found else \"\"
        msg = \"Busiest slots\"+day_part+\":\\n\" + \"\\n\".join(rows)
        return {\"intent\": intent, \"answer\": msg, \"table\": slots.to_dict(orient=\"records\")}

    elif intent == \"add_flight_and_suggest\":
        best, _ = predict_best_slot(ctx, dep_model, arr_model, airline, when, window_slots=4)
        msg = (f\"New flight suggestion: assign {best['slot']} on {best['runway']} \"
               f\"→ predicted dep delay {best['pred_dep_delay']} min.\")
        return {\"intent\": intent, \"answer\": msg, \"details\": best}

    else:
        return {\"intent\": \"unknown\", \"answer\": \"Sorry, I couldn't understand that. Try: 'Best slot for AI-101 tomorrow at 9 am'.\"}

def main():
    ap = argparse.ArgumentParser(description=\"Simple NLP interface for slot/runway Q&A.\")
    ap.add_argument(\"--features_csv\", default=\"synthetic_flight_data_mumbai_features.csv\")
    ap.add_argument(\"--dep_model\", default=\"rf_dep_delay_model.pkl\")
    ap.add_argument(\"--arr_model\", default=\"rf_arr_delay_model.pkl\")
    ap.add_argument(\"--query\", help=\"Single query to answer. If omitted, enters interactive mode.\")
    ap.add_argument(\"--dump_candidates_csv\", default=\"\", help=\"If set, writes candidate slots checked for 'best slot' queries.\")
    args = ap.parse_args()

    ctx = load_context(args.features_csv)
    dep_model = load_model_any(args.dep_model)
    arr_model = load_model_any(args.arr_model)

    if args.query:
        res = handle_query(ctx, dep_model, arr_model, args.query)
        print(json.dumps(res, default=str, indent=2))
        # optionally dump candidates if available
        if args.dump_candidates_csv and res.get(\"details\") and \"slot\" in res[\"details\"]:
            # regenerate to get full candidates list
            best, cands_df = predict_best_slot(ctx, dep_model, arr_model,
                                               res[\"details\"][\"airline\"], pd.Timestamp(res[\"details\"][\"slot\"]), window_slots=4)
            cands_df.to_csv(args.dump_candidates_csv, index=False)
        return

    # Interactive prompt
    print(\"NLP Interface ready. Type a question (or 'exit'):\")
    while True:
        try:
            q = input(\"> \").strip()
        except EOFError:
            break
        if q.lower() in (\"exit\",\"quit\"):
            break
        res = handle_query(ctx, dep_model, arr_model, q)
        print(json.dumps(res, default=str, indent=2))

if __name__ == \"__main__\":
    main()
