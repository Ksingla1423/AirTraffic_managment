import os, json, re, argparse, math
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dateutil import parser as dateparser

# ---- Gemini setup ----
import google.generativeai as genai

GEMINI_MODEL = "gemini-1.5-flash"  # fast & cheap; you can swap to pro
genai.configure(api_key=os.environ.get("GOOGLE_API_KEY"))

def llm_structured_parse(user_query: str):
    """
    Use Gemini to convert free-form question into a structured action.
    Returns a dict with fields below. If missing, we provide sensible defaults.
    """
    sys_prompt = (
        "You are a flight slot/runway planner. Convert any user query into a JSON action.\n"
        "Only return JSON. Fields:\n"
        "{\n"
        '  "intent": one of ["best_slot_for_flight","busiest_slots","add_flight_and_suggest","compare_times","optimize_reschedule"],\n'
        '  "flight_id": string|null,\n'
        '  "airline": string|null,\n'
        '  "datetime_text": string|null,   # e.g. "tomorrow 9 am", "monday 8:30", "2025-08-25 14:00"\n'
        '  "constraints": string|null,     # e.g. "avoid congestion", "no RWY-14/32"\n'
        '  "day_name": string|null,        # e.g. "Monday"\n'
        '  "top_n": integer|null,          # for ranked lists\n'
        '  "window_min": integer|null      # search window in minutes around a time\n'
        "}\n"
        "If unsure, pick the closest intent. Keep JSON strict (no comments)."
    )

    # Ask Gemini to return JSON only
    model = genai.GenerativeModel(
        model_name=GEMINI_MODEL,
        generation_config={"response_mime_type": "application/json"}
    )
    resp = model.generate_content([sys_prompt, f"User: {user_query}"])
    try:
        data = json.loads(resp.text)
    except Exception:
        # fallback minimal
        data = {"intent":"busiest_slots","flight_id":None,"airline":None,"datetime_text":None,
                "constraints":None,"day_name":None,"top_n":10,"window_min":60}
    return data

# ---- Utilities reused from earlier phases ----

def load_model_any(path):
    # Try joblib first (works for joblib and many sklearn pickles), else pickle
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
    # Averages per airline
    ctx["airline_avgs"] = df.groupby("airline")[["airline_avg_dep_delay","airline_avg_arr_delay"]].mean()
    # Maps
    ctx["traffic_map"] = df.groupby("slot_15min")["traffic_density"].mean()
    ctx["runway_util_map"] = df.groupby(["slot_15min","runway"])["runway_utilization"].mean()
    # Globals
    ctx["global_traffic_mean"] = float(df["traffic_density"].mean())
    ctx["global_runway_util_mean"] = float(df["runway_utilization"].mean())
    ctx["global_air_dep_mean"] = float(df["airline_avg_dep_delay"].mean())
    ctx["global_air_arr_mean"] = float(df["airline_avg_arr_delay"].mean())
    # Known runways
    ctx["runways"] = sorted(df["runway"].dropna().unique().tolist()) if "runway" in df.columns else ["RWY-09/27","RWY-14/32"]
    return ctx

def parse_when_to_timestamp(text: str, now=None):
    if not text:
        return None
    now = pd.Timestamp.now(tz="Asia/Kolkata") if now is None else pd.Timestamp(now, tz="Asia/Kolkata")
    # Let dateparser try first:
    try:
        dt = dateparser.parse(text, settings={"RELATIVE_BASE": now.to_pydatetime()})
        if dt is None:
            return None
        return pd.Timestamp(dt, tz="Asia/Kolkata")
    except Exception:
        return None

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

# ---- Actions ----

def act_best_slot_for_flight(ctx, dep_model, arr_model, airline, dt, window_min=60):
    if dt is None:
        dt = pd.Timestamp.now(tz="Asia/Kolkata")
    base_slot = dt.floor("15min")
    steps = int(max(1, window_min // 15))
    if airline is None:
        # default: most frequent airline in data
        airline = ctx["df"]["airline"].value_counts().idxmax()
    cands = []
    for delta in range(-steps, steps+1):
        cand_slot = base_slot + pd.Timedelta(minutes=15*delta)
        for runway in ctx["runways"]:
            X = build_feature_row(ctx, airline, runway, cand_slot)
            dep_pred = float(dep_model.predict(X)[0])
            arr_pred = float(arr_model.predict(X)[0])
            cands.append({
                "airline": airline, "runway": runway, "slot": cand_slot,
                "pred_dep_delay": round(dep_pred,2), "pred_arr_delay": round(arr_pred,2)
            })
    cdf = pd.DataFrame(cands).sort_values(["pred_dep_delay","pred_arr_delay","slot"]).reset_index(drop=True)
    best = cdf.iloc[0].to_dict()
    best["candidates_checked"] = len(cdf)
    return best, cdf

def act_busiest_slots(ctx, day_name=None, top_n=10):
    df = ctx["df"]
    if day_name:
        day_name = day_name.capitalize()
        df = df[df["day_of_week"] == day_name]
    grp = (df.groupby("slot_15min")["traffic_density"].mean().sort_values(ascending=False).head(top_n))
    return grp.reset_index().rename(columns={"slot_15min":"slot","traffic_density":"avg_traffic"})

def act_add_flight_and_suggest(ctx, dep_model, arr_model, airline, dt, window_min=60):
    # same as best_slot but phrased as a suggestion for a new flight
    best, _ = act_best_slot_for_flight(ctx, dep_model, arr_model, airline, dt, window_min)
    return best

# ---- Main handler ----

def handle_free_query(features_csv, dep_model_path, arr_model_path, user_query):
    ctx = load_context(features_csv)
    dep_model = load_model_any(dep_model_path)
    arr_model = load_model_any(arr_model_path)

    parsed = llm_structured_parse(user_query)
    intent = parsed.get("intent") or "busiest_slots"
    airline = parsed.get("airline")
    dt_text = parsed.get("datetime_text")
    day_name = parsed.get("day_name")
    top_n = parsed.get("top_n") or 10
    window_min = parsed.get("window_min") or 60

    dt = parse_when_to_timestamp(dt_text) if dt_text else None

    if intent == "best_slot_for_flight":
        best, _ = act_best_slot_for_flight(ctx, dep_model, arr_model, airline, dt, window_min)
        return {
            "intent": intent,
            "answer": f"Best slot: {best['slot']} on {best['runway']} → predicted dep delay {best['pred_dep_delay']} min, arr delay {best['pred_arr_delay']} min.",
            "details": best
        }

    elif intent == "busiest_slots":
        table = act_busiest_slots(ctx, day_name, top_n)
        lines = [f"{i+1}. {row['slot']} → avg traffic ~{int(row['avg_traffic'])} flights" for i, row in table.iterrows()]
        day_part = f" on {day_name}" if day_name else ""
        return {
            "intent": intent,
            "answer": "Busiest slots"+day_part+":\n" + "\n".join(lines),
            "table": table.to_dict(orient="records")
        }

    elif intent == "add_flight_and_suggest":
        best = act_add_flight_and_suggest(ctx, dep_model, arr_model, airline, dt, window_min)
        return {
            "intent": intent,
            "answer": f"Assign {best['slot']} on {best['runway']} → predicted dep delay {best['pred_dep_delay']} min (arr {best['pred_arr_delay']} min).",
            "details": best
        }

    # Simple fallback → treat as best slot query
    best, _ = act_best_slot_for_flight(ctx, dep_model, arr_model, airline, dt, window_min)
    return {
        "intent": "best_slot_for_flight",
        "answer": f"(Fallback) Best slot: {best['slot']} on {best['runway']} → predicted dep {best['pred_dep_delay']} min, arr {best['pred_arr_delay']} min.",
        "details": best
    }

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Gemini-powered NLP interface for flight slot/runway planning.")
    ap.add_argument("--features_csv", default="synthetic_flight_data_mumbai_features.csv")
    ap.add_argument("--dep_model", default="rf_dep_delay_model.pkl")
    ap.add_argument("--arr_model", default="rf_arr_delay_model.pkl")
    ap.add_argument("--query", required=True, help="Free-form question, e.g., 'Best slot for AI-101 tomorrow 9 am?'")
    args = ap.parse_args()

    res = handle_free_query(args.features_csv, args.dep_model, args.arr_model, args.query)
    print(json.dumps(res, default=str, indent=2))