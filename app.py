# app.py — Streamlit UI (no sidebar) for Mumbai Airport Slot Planner
# Upgrades:
# - Peak-hours analytics (hourly chart + top peak hours table)
# - Busiest slots table on the right panel
# - Optimal times finder (top-N least-delay future slots)
# - Optimizer objective modes: Departure / Arrival / Combined (α weight)
# - Improved cascade disruption penalty with adjacent slot crowding (±1 slot)
# - Arrival model used where relevant
#
# Run:
#   pip install streamlit google-generativeai pandas numpy scikit-learn joblib python-dateutil pulp matplotlib
#   # optional Gemini:
#   # PowerShell:  $env:GEMINI_API_KEY="YOUR_API_KEY"
#   # Mac/Linux:   export GEMINI_API_KEY="YOUR_API_KEY"
#   streamlit run app.py

import os, re, json
import streamlit as st
import pandas as pd
import numpy as np
from dateutil import parser as dateparser
from datetime import timedelta

# -----------------------------
# Helpers: model loading
# -----------------------------
def load_model_any(path: str):
    try:
        import joblib
        return joblib.load(path)
    except Exception:
        import pickle
        with open(path, "rb") as f:
            return pickle.load(f)

def has_pulp():
    try:
        import pulp  # noqa
        return True
    except Exception:
        return False

# -----------------------------
# Gemini (Phase 5 – NLP)
# -----------------------------
USE_GEMINI = True
try:
    import google.generativeai as genai
    if os.environ.get("GEMINI_API_KEY"):
        genai.configure(api_key=os.environ["GEMINI_API_KEY"])
        GEMINI_MODEL = "gemini-1.5-flash"
    else:
        USE_GEMINI = False
except Exception:
    USE_GEMINI = False

def llm_structured_parse(user_query: str) -> dict:
    if USE_GEMINI:
        try:
            sys_prompt = (
                "You are a flight slot/runway planner. Convert any user query into a JSON action.\n"
                "Only return JSON. Fields:\n"
                "{\n"
                '  "intent": one of ["best_slot_for_flight","busiest_slots","add_flight_and_suggest","compare_times","optimize_reschedule","optimal_times"],\n'
                '  "flight_id": string|null,\n'
                '  "airline": string|null,\n'
                '  "datetime_text": string|null,\n'
                '  "constraints": string|null,\n'
                '  "day_name": string|null,\n'
                '  "top_n": integer|null,\n'
                '  "window_min": integer|null\n'
                "}\n"
                "If unsure, pick the closest intent. Keep JSON strict (no comments)."
            )
            model = genai.GenerativeModel(
                model_name=GEMINI_MODEL,
                generation_config={"response_mime_type": "application/json"}
            )
            resp = model.generate_content([sys_prompt, f"User: {user_query}"])
            return json.loads(resp.text)
        except Exception:
            pass
    # Fallback (rules)
    t = user_query.lower()
    intent = "busiest_slots"
    if "best slot" in t or "suggest the best" in t or "recommend the best" in t:
        intent = "best_slot_for_flight"
    elif "busiest" in t or "most congested" in t:
        intent = "busiest_slots"
    elif "add a new flight" in t or ("add" in t and "new flight" in t):
        intent = "add_flight_and_suggest"
    elif "optimal times" in t or "least delay" in t or "best times" in t:
        intent = "optimal_times"
    m_f = re.search(r"\b([a-z]{1,3}-?\d{2,4})\b", t)
    flight_id = m_f.group(1).upper() if m_f else None
    airline = None
    for a in ["Air India","IndiGo","SpiceJet","Vistara","GoAir","Akasa Air"]:
        if a.lower() in t:
            airline = a
            break
    m_time = re.search(r"((?:today|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday).*)", t)
    dt_text = m_time.group(1) if m_time else None
    return {"intent": intent, "flight_id": flight_id, "airline": airline, "datetime_text": dt_text,
            "constraints": None, "day_name": None, "top_n": 10, "window_min": 60}

# -----------------------------
# Phase 2: Context & features
# -----------------------------
@st.cache_data
def load_context(features_csv: str):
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

def parse_when_to_timestamp(text: str, now=None):
    if not text:
        return None
    now = pd.Timestamp.now(tz="Asia/Kolkata") if now is None else pd.Timestamp(now, tz="Asia/Kolkata")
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

# -----------------------------
# Phase 3 – Models & predictions
# -----------------------------
@st.cache_resource
def load_models(dep_model_path: str, arr_model_path: str):
    return load_model_any(dep_model_path), load_model_any(arr_model_path)

def predict_dep_arr(ctx, dep_model, arr_model, airline, runway, slot_ts):
    X = build_feature_row(ctx, airline, runway, slot_ts)
    dep_pred = float(dep_model.predict(X)[0])
    arr_pred = float(arr_model.predict(X)[0])
    return round(dep_pred,2), round(arr_pred,2)

def best_slot_for_flight(ctx, dep_model, arr_model, airline, dt, window_min=60, objective="Departure", alpha=0.5):
    if dt is None:
        dt = pd.Timestamp.now(tz="Asia/Kolkata")
    base_slot = dt.floor("15min")
    steps = int(max(1, window_min // 15))
    if airline is None:
        airline = ctx["df"]["airline"].value_counts().idxmax()
    rows = []
    for delta in range(-steps, steps+1):
        cand_slot = base_slot + pd.Timedelta(minutes=15*delta)
        for runway in ctx["runways"]:
            dep_pred, arr_pred = predict_dep_arr(ctx, dep_model, arr_model, airline, runway, cand_slot)
            if objective == "Departure":
                score = dep_pred
            elif objective == "Arrival":
                score = arr_pred
            else:
                score = alpha*dep_pred + (1-alpha)*arr_pred
            rows.append({
                "airline": airline, "slot": cand_slot, "runway": runway,
                "pred_dep_delay": dep_pred, "pred_arr_delay": arr_pred, "score": score
            })
    cdf = pd.DataFrame(rows).sort_values(["score","slot"]).reset_index(drop=True)
    best = cdf.iloc[0].to_dict()
    best["candidates_checked"] = len(cdf)
    return best, cdf

def busiest_slots(ctx, day_name=None, top_n=10):
    df = ctx["df"]
    if day_name:
        day_name = day_name.capitalize()
        df = df[df["day_of_week"] == day_name]
    grp = (df.groupby("slot_15min")["traffic_density"].mean().sort_values(ascending=False).head(top_n))
    return grp.reset_index().rename(columns={"slot_15min":"slot","traffic_density":"avg_traffic"})

def optimal_times(ctx, dep_model, arr_model, airline=None, horizon_hours=12, top_n=5, objective="Departure", alpha=0.5):
    """Find top-N least-delay future slots across all runways in the next horizon."""
    now = pd.Timestamp.now(tz="Asia/Kolkata").ceil("15min")
    if airline is None:
        airline = ctx["df"]["airline"].value_counts().idxmax()
    slots = [now + pd.Timedelta(minutes=15*i) for i in range(int(horizon_hours*60/15))]
    rows = []
    for s in slots:
        for rw in ctx["runways"]:
            dep_pred, arr_pred = predict_dep_arr(ctx, dep_model, arr_model, airline, rw, s)
            if objective == "Departure":
                score = dep_pred
            elif objective == "Arrival":
                score = arr_pred
            else:
                score = alpha*dep_pred + (1-alpha)*arr_pred
            rows.append({"slot": s, "runway": rw, "airline": airline,
                         "pred_dep_delay": dep_pred, "pred_arr_delay": arr_pred, "score": score})
    df = pd.DataFrame(rows).sort_values(["score","slot"]).head(top_n).reset_index(drop=True)
    return df

# -----------------------------
# Phase 4 – Optimizer (with improved cascade)
# -----------------------------
def optimize_schedule(ctx, dep_model, arr_model,
                      window_slots=2, runway_capacity=3, slot_capacity=None,
                      lambda_cascade=0.2, lambda_adjacent=0.1,
                      max_flights=200, objective="Departure", alpha=0.5):
    # Build candidate list around each original flight’s slot
    base = ctx["df"][["flight_id","airline","slot_15min"]].drop_duplicates("flight_id").sort_values("slot_15min").head(max_flights)
    cands = []
    for _, r in base.iterrows():
        orig_slot = pd.to_datetime(r["slot_15min"])
        airline = r["airline"]
        for d in range(-window_slots, window_slots+1):
            cand_slot = orig_slot + pd.Timedelta(minutes=15*d)
            for runway in ctx["runways"]:
                dep_pred, arr_pred = predict_dep_arr(ctx, dep_model, arr_model, airline, runway, cand_slot)
                # Core score based on chosen objective
                if objective == "Departure":
                    core = dep_pred
                elif objective == "Arrival":
                    core = arr_pred
                else:
                    core = alpha*dep_pred + (1-alpha)*arr_pred
                cands.append({
                    "flight_id": r["flight_id"], "airline": airline,
                    "cand_slot": cand_slot, "runway": runway,
                    "pred_dep_delay": dep_pred, "pred_arr_delay": arr_pred,
                    "core": core
                })
    C = pd.DataFrame(cands)

    # Cascade risk: penalize crowding in same slot and adjacent slots (±1)
    slot_counts = C.groupby("cand_slot")["flight_id"].nunique()
    adj_counts = {}
    unique_slots = sorted(slot_counts.index)
    slot_index = {s:i for i,s in enumerate(unique_slots)}
    for s in unique_slots:
        i = slot_index[s]
        count_here = slot_counts.get(s, 0)
        count_prev = slot_counts.get(unique_slots[i-1], 0) if i-1 >= 0 else 0
        count_next = slot_counts.get(unique_slots[i+1], 0) if i+1 < len(unique_slots) else 0
        adj_counts[s] = count_here + 0.5*(count_prev + count_next)

    C["cascade_penalty"] = C["cand_slot"].map(lambda s: lambda_cascade*slot_counts.get(s,0) + lambda_adjacent*adj_counts.get(s,0))
    C["cost"] = C["core"] + C["cascade_penalty"]

    if has_pulp():
        import pulp
        flights = sorted(C["flight_id"].unique())
        slots = sorted(C["cand_slot"].unique())
        runways = sorted(C["runway"].unique())

        prob = pulp.LpProblem("Runway_Slot_Assignment", pulp.LpMinimize)
        keys = list(C[["flight_id","cand_slot","runway"]].drop_duplicates().itertuples(index=False, name=None))
        x = pulp.LpVariable.dicts("x", keys, lowBound=0, upBound=1, cat=pulp.LpBinary)

        cost_map = {(row.flight_id, row.cand_slot, row.runway): float(row.cost) for _, row in C.iterrows()}
        prob += pulp.lpSum(cost_map[k]*x[k] for k in keys)

        # Each flight once
        for f in flights:
            fkeys = [k for k in keys if k[0]==f]
            prob += pulp.lpSum(x[k] for k in fkeys) == 1

        # Capacity per (slot, runway)
        for s in slots:
            for r in runways:
                sr_keys = [k for k in keys if (k[1]==s and k[2]==r)]
                if sr_keys:
                    prob += pulp.lpSum(x[k] for k in sr_keys) <= runway_capacity

        # Optional overall slot capacity
        if slot_capacity is not None:
            for s in slots:
                s_keys = [k for k in keys if k[1]==s]
                if s_keys:
                    prob += pulp.lpSum(x[k] for k in s_keys) <= slot_capacity

        prob.solve(pulp.PULP_CBC_CMD(msg=False))
        chosen = []
        for k, var in x.items():
            if var.value() and var.value() > 0.5:
                f, s, r = k
                row = C[(C.flight_id==f) & (C.cand_slot==s) & (C.runway==r)].iloc[0]
                chosen.append({"flight_id": f, "cand_slot": s, "runway": r, "assign": 1,
                               "pred_dep_delay": row.pred_dep_delay, "pred_arr_delay": row.pred_arr_delay,
                               "cost": row.cost})
        out = pd.DataFrame(chosen).sort_values(["cand_slot","runway"]).reset_index(drop=True)
        return out
    else:
        # Greedy fallback per (slot, runway) by lowest cost, then dedupe flights keeping best
        out_rows = []
        for (s, r), g in C.groupby(["cand_slot","runway"]):
            out_rows.append(g.sort_values("cost").head(runway_capacity))
        out = pd.concat(out_rows).sort_values("cost")
        out = out.drop_duplicates("flight_id", keep="first").sort_values(["cand_slot","runway"]).reset_index(drop=True)
        return out

# -----------------------------
# Streamlit UI (NO SIDEBAR)
# -----------------------------
st.set_page_config(page_title="Mumbai Slot Planner", layout="wide")
st.title("🛫 Mumbai Airport – Smart Slot & Runway Planner")

# Inline settings
st.subheader("⚙ Settings")
c1, c2, c3 = st.columns(3)
with c1:
    features_csv = st.text_input("Features CSV", "synthetic_flight_data_mumbai_features.csv")
with c2:
    dep_model_path = st.text_input("Departure model (.pkl/.joblib)", "rf_dep_delay_model.pkl")
with c3:
    arr_model_path = st.text_input("Arrival model (.pkl/.joblib)", "rf_arr_delay_model.pkl")

c4, c5, c6 = st.columns(3)
with c4:
    window_slots = st.slider("Optimizer: search ± slots (15-min each)", 1, 6, 2)
with c5:
    runway_capacity = st.slider("Runway capacity per slot", 1, 6, 3)
with c6:
    slot_capacity_enable = st.checkbox("Enable overall slot capacity", value=True)
slot_capacity = st.slider("Overall slot capacity per 15-min slot", 1, 12, 6) if slot_capacity_enable else None

c7, c8, c9 = st.columns(3)
with c7:
    lambda_cascade = st.slider("Cascade penalty λ (same slot)", 0.0, 1.0, 0.2, 0.05)
with c8:
    lambda_adjacent = st.slider("Adjacent-slot penalty λ (±1 slot)", 0.0, 1.0, 0.1, 0.05)
with c9:
    max_flights = st.slider("Max flights optimized", 20, 1000, 200, 20)

c10, c11 = st.columns(2)
with c10:
    objective = st.selectbox("Objective", ["Departure","Arrival","Combined"])
with c11:
    alpha = st.slider("Combined weight α (dep)", 0.0, 1.0, 0.5, 0.05)

st.markdown("---")

# Load data/models
try:
    ctx = load_context(features_csv)
    dep_model, arr_model = load_models(dep_model_path, arr_model_path)
    data_ok = True
except Exception as e:
    st.error(f"Failed to load data/models: {e}")
    data_ok = False

left, right = st.columns([1.05, 1.4])

# -------- Left: Chat / Q&A --------
with left:
    st.subheader("💬 Ask the planner")
    example = "Optimal times for IndiGo in next 6 hours"  # free-flow; Gemini or rules will parse
    prompt = st.text_input("Type your question", value=example)
    ask = st.button("Ask")
    if ask and data_ok:
        parsed = llm_structured_parse(prompt)
        dt = parse_when_to_timestamp(parsed.get("datetime_text"))
        intent = parsed.get("intent") or "busiest_slots"
        airline = parsed.get("airline")
        day_name = parsed.get("day_name")
        top_n = parsed.get("top_n") or 10
        window_min = parsed.get("window_min") or 60

        if intent == "best_slot_for_flight":
            best, cands = best_slot_for_flight(ctx, dep_model, arr_model, airline, dt, window_min, objective, alpha)
            msg = f"Best slot: *{best['slot']}* on *{best['runway']}* → dep {best['pred_dep_delay']} min, arr {best['pred_arr_delay']} min."
            if objective == "Combined":
                msg += f" (score {best['score']:.2f})"
            st.success(msg)
            with st.expander("Candidates checked"):
                st.dataframe(cands, use_container_width=True)

        elif intent == "busiest_slots":
            table = busiest_slots(ctx, day_name, top_n)
            head = f"Busiest slots{' on '+day_name if day_name else ''}"
            st.info(head)
            st.dataframe(table, use_container_width=True)

        elif intent == "add_flight_and_suggest":
            best, cands = best_slot_for_flight(ctx, dep_model, arr_model, airline, dt, window_min, objective, alpha)
            st.success(f"New flight: assign *{best['slot']}* on *{best['runway']}* → dep {best['pred_dep_delay']} min, arr {best['pred_arr_delay']} min.")
            with st.expander("Candidates checked"):
                st.dataframe(cands, use_container_width=True)

        elif intent == "optimal_times":
            # parse simple horizon if present in text
            horizon_hours = 12
            m = re.search(r"next\s+(\d+)\s*hour", prompt.lower())
            if m:
                horizon_hours = int(m.group(1))
            df_opt = optimal_times(ctx, dep_model, arr_model, airline, horizon_hours, top_n=min(10,top_n),
                                   objective=objective, alpha=alpha)
            st.success("Top recommended windows (least predicted delay):")
            st.dataframe(df_opt, use_container_width=True)

        else:
            best, cands = best_slot_for_flight(ctx, dep_model, arr_model, airline, dt, window_min, objective, alpha)
            st.success(f"(Fallback) Best slot: *{best['slot']}* on *{best['runway']}* → dep {best['pred_dep_delay']} min, arr {best['pred_arr_delay']} min.")
            with st.expander("Candidates checked"):
                st.dataframe(cands, use_container_width=True)

# -------- Right: Analytics + Optimizer --------
with right:
    st.subheader("📊 Schedule & Analytics")

    if data_ok:
        base_df = ctx["df"].copy()

        # 1) Avg departure delay per slot proxy (or traffic density if dep_delay not present)
        if "dep_delay" in base_df.columns:
            delay_per_slot = base_df.groupby("slot_15min")["dep_delay"].mean().reset_index()
            delay_per_slot.rename(columns={"dep_delay":"avg_dep_delay"}, inplace=True)
        else:
            delay_per_slot = base_df.groupby("slot_15min")["traffic_density"].mean().reset_index()
            delay_per_slot.rename(columns={"traffic_density":"avg_dep_delay"}, inplace=True)

        # 2) Runway utilization
        if "runway_utilization" in base_df.columns:
            runway_util = base_df.groupby("runway")["runway_utilization"].mean().reset_index()
        else:
            runway_util = base_df.groupby("runway")["flight_id"].count().reset_index().rename(columns={"flight_id":"utilization"})

        # 3) Peak hours (hourly mean dep_delay proxy)
        base_df["hour"] = base_df["slot_15min"].dt.hour
        if "dep_delay" in base_df.columns:
            peak_hours = base_df.groupby("hour")["dep_delay"].mean().reset_index().rename(columns={"dep_delay":"avg_dep_delay"})
        else:
            peak_hours = base_df.groupby("hour")["traffic_density"].mean().reset_index().rename(columns={"traffic_density":"avg_dep_delay"})
        peak_hours_sorted = peak_hours.sort_values("avg_dep_delay", ascending=False).head(6)

        c1, c2 = st.columns(2)
        with c1:
            st.caption("Average departure delay per 15-min slot (baseline)")
            st.line_chart(delay_per_slot.set_index("slot_15min"))
        with c2:
            st.caption("Runway utilization (baseline)")
            st.bar_chart(runway_util.set_index("runway"))

        c3, c4 = st.columns(2)
        with c3:
            st.caption("Average delay by hour (peak-time view)")
            st.bar_chart(peak_hours.set_index("hour"))
        with c4:
            st.caption("Top peak hours (highest avg delay)")
            st.dataframe(peak_hours_sorted.reset_index(drop=True), use_container_width=True)

        # Busiest slots (top 10 by traffic density)
        st.markdown("*Busiest slots (top 10 by traffic density):*")
        busiest = busiest_slots(ctx, None, 10)
        st.dataframe(busiest, use_container_width=True)

        st.markdown("---")
        st.subheader("🧠 Optimized Schedule")
        run_opt = st.button("Run Optimizer")
        if run_opt:
            opt = optimize_schedule(
                ctx, dep_model, arr_model,
                window_slots=window_slots,
                runway_capacity=runway_capacity,
                slot_capacity=slot_capacity if slot_capacity_enable else None,
                lambda_cascade=lambda_cascade,
                lambda_adjacent=lambda_adjacent,
                max_flights=max_flights,
                objective=objective,
                alpha=alpha
            )
            st.dataframe(opt, use_container_width=True)

            # Baseline vs optimized totals (use predicted objective)
            sample = ctx["df"][["flight_id","airline","slot_15min"]].drop_duplicates("flight_id").head(max_flights)
            base_scores = []
            for _, r in sample.iterrows():
                # best runway on original slot for fairness
                vals = []
                for rw in ctx["runways"]:
                    dep, arr = predict_dep_arr(ctx, dep_model, arr_model, r["airline"], rw, r["slot_15min"])
                    if objective == "Departure":
                        sc = dep
                    elif objective == "Arrival":
                        sc = arr
                    else:
                        sc = alpha*dep + (1-alpha)*arr
                    vals.append(sc)
                base_scores.append({"flight_id": r["flight_id"], "baseline_score": float(np.min(vals))})
            base_scores = pd.DataFrame(base_scores)

            merged = opt.merge(base_scores, on="flight_id", how="left")
            baseline_total = merged["baseline_score"].sum()
            optimized_total = (alpha*merged["pred_dep_delay"] + (1-alpha)*merged["pred_arr_delay"]).sum() if objective=="Combined" \
                              else (merged["pred_dep_delay"].sum() if objective=="Departure" else merged["pred_arr_delay"].sum())
            reduction = baseline_total - optimized_total

            st.success(
                f"Estimated total {objective.lower()} cost: *baseline {baseline_total:.1f}* → *optimized {optimized_total:.1f}* "
                f"(reduction *{reduction:.1f}*)"
            )

            # High-impact flights (largest individual improvement)
            imp_rows = []
            for _, r in sample.iterrows():
                f = r["flight_id"]
                base_sc = base_scores.loc[base_scores["flight_id"]==f, "baseline_score"]
                if base_sc.empty: 
                    continue
                base_sc = float(base_sc.values[0])
                chosen = opt[opt["flight_id"] == f]
                if chosen.empty:
                    continue
                new_dep = float(chosen.iloc[0]["pred_dep_delay"])
                new_arr = float(chosen.iloc[0]["pred_arr_delay"])
                new_sc = alpha*new_dep + (1-alpha)*new_arr if objective=="Combined" else (new_dep if objective=="Departure" else new_arr)
                imp_rows.append({
                    "flight_id": f,
                    "improvement": base_sc - new_sc,
                    "new_slot": chosen.iloc[0]["cand_slot"],
                    "new_runway": chosen.iloc[0]["runway"]
                })
            if imp_rows:
                imp = pd.DataFrame(imp_rows).sort_values("improvement", ascending=False).head(10)
                st.markdown("*Top 10 high-impact flights (largest reduction):*")
                st.dataframe(imp, use_container_width=True)