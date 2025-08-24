# app_enhanced.py — Enhanced Mumbai Airport Slot Planner with Advanced Optimization
# Run: streamlit run app_enhanced.py

import os, re, json, warnings
import streamlit as st
import pandas as pd
import numpy as np
from dateutil import parser as dateparser
from datetime import timedelta, datetime
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from collections import defaultdict, deque
import networkx as nx

warnings.filterwarnings('ignore')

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
        import pulp
        return True
    except Exception:
        return False

# -----------------------------
# Gemini (NLP) - Enhanced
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
                '  "intent": one of ["best_slot_for_flight","busiest_slots","add_flight_and_suggest","compare_times","optimize_reschedule","optimal_times","peak_analysis","runway_constraints","cascading_analysis","schedule_optimization","impact_analysis"],\n'
                '  "flight_id": string|null,\n'
                '  "airline": string|null,\n'
                '  "datetime_text": string|null,\n'
                '  "constraints": string|null,\n'
                '  "day_name": string|null,\n'
                '  "top_n": integer|null,\n'
                '  "window_min": integer|null,\n'
                '  "analysis_type": string|null\n'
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
    
    # Enhanced fallback parsing
    t = user_query.lower()
    intent = "busiest_slots"
    
    if any(term in t for term in ["peak time", "peak hour", "rush hour", "congested period"]):
        intent = "peak_analysis"
    elif any(term in t for term in ["runway constraint", "runway capacity", "runway limit"]):
        intent = "runway_constraints"
    elif any(term in t for term in ["cascading", "domino effect", "disruption chain", "ripple effect"]):
        intent = "cascading_analysis"
    elif any(term in t for term in ["optimize schedule", "reschedule", "reorganize flights"]):
        intent = "schedule_optimization"
    elif any(term in t for term in ["high impact", "critical flight", "important flight"]):
        intent = "impact_analysis"
    elif "best slot" in t or "suggest the best" in t:
        intent = "best_slot_for_flight"
    elif "busiest" in t or "most congested" in t:
        intent = "busiest_slots"
    elif "optimal times" in t or "least delay" in t:
        intent = "optimal_times"
    
    # Extract parameters
    m_f = re.search(r"\b([a-z]{1,3}-?\d{2,4})\b", t)
    flight_id = m_f.group(1).upper() if m_f else None
    
    airline = None
    for a in ["Air India","IndiGo","SpiceJet","Vistara","GoAir","Akasa Air"]:
        if a.lower() in t:
            airline = a
            break
    
    m_time = re.search(r"((?:today|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday).*)", t)
    dt_text = m_time.group(1) if m_time else None
    
    return {
        "intent": intent, "flight_id": flight_id, "airline": airline, 
        "datetime_text": dt_text, "constraints": None, "day_name": None, 
        "top_n": 10, "window_min": 60, "analysis_type": None
    }

# -----------------------------
# Enhanced Context & Features
# -----------------------------
@st.cache_data
def load_context(features_csv: str):
    df = pd.read_csv(features_csv, parse_dates=["slot_15min","scheduled_dep"], low_memory=False)
    
    # Ensure timezone-naive datetime objects
    df["slot_15min"] = pd.to_datetime(df["slot_15min"]).dt.tz_localize(None)
    if "scheduled_dep" in df.columns:
        df["scheduled_dep"] = pd.to_datetime(df["scheduled_dep"]).dt.tz_localize(None)
    
    ctx = {"df": df}
    ctx["min_slot"] = df["slot_15min"].min()
    ctx["max_slot"] = df["slot_15min"].max()
    ctx["airline_avgs"] = df.groupby("airline")[["airline_avg_dep_delay","airline_avg_arr_delay"]].mean()
    ctx["traffic_map"] = df.groupby("slot_15min")["traffic_density"].mean()
    ctx["runway_util_map"] = df.groupby(["slot_15min","runway"])["runway_utilization"].mean()
    
    # Enhanced statistics
    ctx["global_traffic_mean"] = float(df["traffic_density"].mean())
    ctx["global_runway_util_mean"] = float(df["runway_utilization"].mean())
    ctx["global_air_dep_mean"] = float(df["airline_avg_dep_delay"].mean())
    ctx["global_air_arr_mean"] = float(df["airline_avg_arr_delay"].mean())
    ctx["runways"] = sorted(df["runway"].dropna().unique().tolist()) if "runway" in df.columns else ["RWY-09/27","RWY-14/32"]
    
    # Peak time analysis
    ctx["hourly_traffic"] = df.groupby(df["slot_15min"].dt.hour)["traffic_density"].mean()
    ctx["daily_patterns"] = df.groupby([df["slot_15min"].dt.day_name(), df["slot_15min"].dt.hour])["traffic_density"].mean()
    
    # Runway constraints
    ctx["runway_capacity"] = {"RWY-09/27": 3, "RWY-14/32": 3}  # flights per 15min slot
    ctx["runway_hourly_stats"] = df.groupby(["runway", df["slot_15min"].dt.hour]).agg({
        "traffic_density": ["mean", "max"],
        "runway_utilization": ["mean", "max"]
    }).round(2)
    
    return ctx

def parse_when_to_timestamp(text: str, now=None):
    if not text:
        return None
    now = pd.Timestamp.now() if now is None else pd.Timestamp(now)
    try:
        dt = dateparser.parse(text, settings={"RELATIVE_BASE": now.to_pydatetime()})
        if dt is None:
            return None
        return pd.Timestamp(dt).tz_localize(None)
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
    
    if hasattr(slot_15min, 'tz') and slot_15min.tz is not None:
        slot_15min_naive = slot_15min.tz_localize(None)
    else:
        slot_15min_naive = slot_15min
        
    if hasattr(min_slot, 'tz') and min_slot.tz is not None:
        min_slot_naive = min_slot.tz_localize(None)
    else:
        min_slot_naive = min_slot
    
    slot_index = int((slot_15min_naive - min_slot_naive) / pd.Timedelta(minutes=15))
    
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
        "airline": airline, "runway": runway, "traffic_density": td,
        "runway_utilization": ru, "airline_avg_dep_delay": a_dep, 
        "airline_avg_arr_delay": a_arr, "day_of_week": day,
        "hour": hr, "time_period": period, "slot_index": slot_index
    }])

# -----------------------------
# Enhanced Models & Predictions
# -----------------------------
@st.cache_resource
def load_models(dep_model_path: str, arr_model_path: str):
    return load_model_any(dep_model_path), load_model_any(arr_model_path)

def predict_dep_arr(ctx, dep_model, arr_model, airline, runway, slot_ts):
    X = build_feature_row(ctx, airline, runway, slot_ts)
    dep_pred = float(dep_model.predict(X)[0])
    arr_pred = float(arr_model.predict(X)[0])
    return round(dep_pred,2), round(arr_pred,2)

# -----------------------------
# NEW: Peak Time Analysis
# -----------------------------
def analyze_peak_times(ctx, day_name=None, threshold_percentile=75):
    """Identify peak traffic periods and delay patterns"""
    df = ctx["df"]
    if day_name:
        df = df[df["day_of_week"] == day_name.capitalize()]
    
    # Hourly analysis
    hourly_stats = df.groupby(df["slot_15min"].dt.hour).agg({
        "traffic_density": ["mean", "std", "max"],
        "airline_avg_dep_delay": ["mean", "std"],
        "airline_avg_arr_delay": ["mean", "std"],
        "runway_utilization": ["mean", "max"]
    }).round(2)
    
    # Identify peak hours
    traffic_threshold = df["traffic_density"].quantile(threshold_percentile / 100)
    peak_slots = df[df["traffic_density"] >= traffic_threshold]["slot_15min"].dt.hour.value_counts().sort_index()
    
    # 15-minute slot analysis for more granular peaks
    slot_analysis = df.groupby("slot_15min").agg({
        "traffic_density": "mean",
        "airline_avg_dep_delay": "mean",
        "airline_avg_arr_delay": "mean"
    }).sort_values("traffic_density", ascending=False).head(20)
    
    return {
        "hourly_stats": hourly_stats,
        "peak_hours": peak_slots,
        "peak_slots": slot_analysis,
        "threshold": traffic_threshold,
        "peak_definition": f"Top {100-threshold_percentile}% traffic density"
    }

# -----------------------------
# NEW: Runway Constraint Analysis
# -----------------------------
def analyze_runway_constraints(ctx, time_window_hours=24):
    """Analyze runway capacity utilization and constraints"""
    df = ctx["df"]
    now = pd.Timestamp.now().floor("15min")
    future_df = df[df["slot_15min"] >= now].head(int(time_window_hours * 4))  # 4 slots per hour
    
    # Runway utilization by hour
    runway_hourly = future_df.groupby(["runway", future_df["slot_15min"].dt.hour]).agg({
        "runway_utilization": ["mean", "max", "count"],
        "traffic_density": "mean"
    }).round(2)
    
    # Capacity analysis
    capacity_analysis = []
    for runway in ctx["runways"]:
        runway_data = future_df[future_df["runway"] == runway]
        max_capacity = ctx["runway_capacity"].get(runway, 3)
        
        # Group by 15-min slots
        slot_counts = runway_data.groupby("slot_15min").size()
        over_capacity = slot_counts[slot_counts > max_capacity]
        
        capacity_analysis.append({
            "runway": runway,
            "max_capacity_per_slot": max_capacity,
            "avg_utilization": runway_data["runway_utilization"].mean(),
            "peak_utilization": runway_data["runway_utilization"].max(),
            "over_capacity_slots": len(over_capacity),
            "total_slots_analyzed": len(slot_counts)
        })
    
    # Bottleneck identification
    bottlenecks = future_df.groupby("slot_15min").agg({
        "runway_utilization": "max",
        "traffic_density": "mean"
    }).sort_values("runway_utilization", ascending=False).head(10)
    
    return {
        "runway_hourly": runway_hourly,
        "capacity_analysis": pd.DataFrame(capacity_analysis),
        "bottlenecks": bottlenecks,
        "time_window": f"Next {time_window_hours} hours"
    }

# -----------------------------
# NEW: Cascading Disruption Analysis
# -----------------------------
def analyze_cascading_disruptions(ctx, dep_model, arr_model, initial_delay_minutes=30, propagation_factor=0.6):
    """Model cascading effects of delays through the system"""
    df = ctx["df"].copy()
    now = pd.Timestamp.now().floor("15min")
    future_flights = df[df["slot_15min"] >= now].head(100).copy()
    
    # Create flight network based on runway and temporal proximity
    G = nx.DiGraph()
    flights_list = []
    
    for idx, row in future_flights.iterrows():
        flight_id = f"FL_{idx}"
        G.add_node(flight_id, **row.to_dict())
        flights_list.append((flight_id, row))
    
    # Add edges for flights that could affect each other
    for i, (fid1, flight1) in enumerate(flights_list):
        for j, (fid2, flight2) in enumerate(flights_list[i+1:], i+1):
            time_diff = abs((flight2["slot_15min"] - flight1["slot_15min"]).total_seconds() / 60)
            
            # Connect flights on same runway within 60 minutes
            if (flight1["runway"] == flight2["runway"] and time_diff <= 60):
                weight = max(0.1, 1 - (time_diff / 60))
                G.add_edge(fid1, fid2, weight=weight, delay_factor=propagation_factor)
    
    # Simulate cascading delays
    delay_propagation = {}
    initial_flight = flights_list[0][0] if flights_list else None
    
    if initial_flight:
        # BFS propagation
        queue = deque([(initial_flight, initial_delay_minutes)])
        delay_propagation[initial_flight] = initial_delay_minutes
        
        while queue:
            current_flight, current_delay = queue.popleft()
            
            for neighbor in G.successors(current_flight):
                edge_data = G[current_flight][neighbor]
                propagated_delay = current_delay * edge_data["delay_factor"] * edge_data["weight"]
                
                if propagated_delay > 5:  # Only propagate significant delays
                    if neighbor not in delay_propagation or delay_propagation[neighbor] < propagated_delay:
                        delay_propagation[neighbor] = propagated_delay
                        queue.append((neighbor, propagated_delay))
    
    # Calculate impact metrics
    total_affected = len(delay_propagation)
    total_delay_minutes = sum(delay_propagation.values())
    avg_delay = total_delay_minutes / max(1, total_affected)
    
    # Create disruption report
    disruption_details = []
    for flight_id, delay in delay_propagation.items():
        flight_data = G.nodes[flight_id]
        disruption_details.append({
            "flight_id": flight_id,
            "slot": flight_data["slot_15min"],
            "runway": flight_data["runway"],
            "airline": flight_data["airline"],
            "cascaded_delay": round(delay, 2),
            "original_traffic": flight_data["traffic_density"]
        })
    
    return {
        "total_affected_flights": total_affected,
        "total_delay_minutes": round(total_delay_minutes, 2),
        "average_delay": round(avg_delay, 2),
        "disruption_details": pd.DataFrame(disruption_details),
        "network_stats": {
            "nodes": G.number_of_nodes(),
            "edges": G.number_of_edges(),
            "density": nx.density(G)
        },
        "initial_delay": initial_delay_minutes,
        "propagation_factor": propagation_factor
    }

# -----------------------------
# NEW: High-Impact Flight Analysis
# -----------------------------
def identify_high_impact_flights(ctx, dep_model, arr_model, impact_threshold=0.7):
    """Identify flights that have high potential for causing disruptions"""
    df = ctx["df"].copy()
    now = pd.Timestamp.now().floor("15min")
    future_flights = df[df["slot_15min"] >= now].head(100).copy()
    
    impact_scores = []
    
    for idx, flight in future_flights.iterrows():
        # Predict delays
        dep_delay, arr_delay = predict_dep_arr(
            ctx, dep_model, arr_model, 
            flight["airline"], flight["runway"], flight["slot_15min"]
        )
        
        # Calculate impact factors
        traffic_factor = flight["traffic_density"] / ctx["global_traffic_mean"]
        runway_factor = flight["runway_utilization"] / ctx["global_runway_util_mean"]
        delay_factor = (dep_delay + arr_delay) / (ctx["global_air_dep_mean"] + ctx["global_air_arr_mean"] + 1)
        
        # Peak time multiplier
        hour = flight["slot_15min"].hour
        peak_multiplier = 1.5 if hour in [7, 8, 9, 17, 18, 19, 20] else 1.0
        
        # Composite impact score
        impact_score = (traffic_factor * 0.3 + runway_factor * 0.3 + delay_factor * 0.4) * peak_multiplier
        
        impact_scores.append({
            "flight_index": idx,
            "slot": flight["slot_15min"],
            "airline": flight["airline"],
            "runway": flight["runway"],
            "predicted_dep_delay": dep_delay,
            "predicted_arr_delay": arr_delay,
            "traffic_density": flight["traffic_density"],
            "runway_utilization": flight["runway_utilization"],
            "impact_score": round(impact_score, 3),
            "risk_level": "HIGH" if impact_score > impact_threshold else "MEDIUM" if impact_score > 0.4 else "LOW"
        })
    
    impact_df = pd.DataFrame(impact_scores).sort_values("impact_score", ascending=False)
    high_impact = impact_df[impact_df["impact_score"] > impact_threshold]
    
    return {
        "high_impact_flights": high_impact,
        "all_flights_impact": impact_df,
        "summary": {
            "total_flights_analyzed": len(impact_df),
            "high_impact_count": len(high_impact),
            "high_impact_percentage": round(len(high_impact) / len(impact_df) * 100, 2),
            "avg_impact_score": round(impact_df["impact_score"].mean(), 3)
        }
    }

# -----------------------------
# NEW: Comprehensive Schedule Optimization
# -----------------------------
def optimize_flight_schedule(ctx, dep_model, arr_model, optimization_window_hours=6, max_iterations=100):
    """Optimize entire flight schedule to minimize delays and conflicts"""
    df = ctx["df"].copy()
    now = pd.Timestamp.now().floor("15min")
    flights_to_optimize = df[
        (df["slot_15min"] >= now) & 
        (df["slot_15min"] <= now + pd.Timedelta(hours=optimization_window_hours))
    ].copy()
    
    if len(flights_to_optimize) == 0:
        return {"message": "No flights in optimization window", "optimized_flights": pd.DataFrame()}
    
    optimization_results = []
    
    # For each flight, find better alternatives
    for idx, flight in flights_to_optimize.iterrows():
        original_slot = flight["slot_15min"]
        airline = flight["airline"]
        runway = flight["runway"]
        
        # Get original predictions
        orig_dep, orig_arr = predict_dep_arr(ctx, dep_model, arr_model, airline, runway, original_slot)
        original_score = orig_dep + orig_arr  # Total delay
        
        # Search for better slots within ±2 hours
        best_slot = original_slot
        best_runway = runway
        best_score = original_score
        best_dep = orig_dep
        best_arr = orig_arr
        
        search_range = 8  # ±2 hours in 15-min increments
        for delta in range(-search_range, search_range + 1):
            candidate_slot = original_slot + pd.Timedelta(minutes=15 * delta)
            
            # Skip if outside window
            if candidate_slot < now or candidate_slot > now + pd.Timedelta(hours=optimization_window_hours):
                continue
                
            for candidate_runway in ctx["runways"]:
                dep_pred, arr_pred = predict_dep_arr(ctx, dep_model, arr_model, airline, candidate_runway, candidate_slot)
                score = dep_pred + arr_pred
                
                # Check if this is better
                if score < best_score:
                    best_slot = candidate_slot
                    best_runway = candidate_runway
                    best_score = score
                    best_dep = dep_pred
                    best_arr = arr_pred
        
        # Calculate improvement
        improvement = original_score - best_score
        optimization_results.append({
            "flight_index": idx,
            "original_slot": original_slot,
            "optimized_slot": best_slot,
            "original_runway": runway,
            "optimized_runway": best_runway,
            "airline": airline,
            "original_dep_delay": orig_dep,
            "original_arr_delay": orig_arr,
            "optimized_dep_delay": best_dep,
            "optimized_arr_delay": best_arr,
            "delay_improvement": round(improvement, 2),
            "slot_changed": original_slot != best_slot,
            "runway_changed": runway != best_runway
        })
    
    results_df = pd.DataFrame(optimization_results)
    
    # Summary statistics
    total_improvement = results_df["delay_improvement"].sum()
    flights_improved = len(results_df[results_df["delay_improvement"] > 0])
    slots_changed = len(results_df[results_df["slot_changed"]])
    runways_changed = len(results_df[results_df["runway_changed"]])
    
    return {
        "optimized_schedule": results_df.sort_values("delay_improvement", ascending=False),
        "summary": {
            "total_flights": len(results_df),
            "flights_improved": flights_improved,
            "slots_changed": slots_changed,
            "runways_changed": runways_changed,
            "total_delay_reduction": round(total_improvement, 2),
            "avg_improvement_per_flight": round(total_improvement / len(results_df), 2),
            "optimization_window": f"{optimization_window_hours} hours"
        }
    }

# -----------------------------
# Original Functions (Enhanced)
# -----------------------------
def best_slot_for_flight(ctx, dep_model, arr_model, airline, dt, window_min=60, objective="Departure", alpha=0.5):
    if dt is None:
        dt = pd.Timestamp.now()
    base_slot = pd.to_datetime(dt).floor("15min").tz_localize(None)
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
    now = pd.Timestamp.now().ceil("15min").tz_localize(None)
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
# Visualization Functions
# -----------------------------
def create_peak_analysis_chart(peak_data):
    """Create visualizations for peak time analysis"""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Hourly Traffic Density", "Peak Hours Distribution", "Delay Patterns", "Top Congested Slots"),
        specs=[[{"secondary_y": True}, {"type": "bar"}], [{"secondary_y": True}, {"type": "bar"}]]
    )
    
    # Hourly traffic
    hours = list(range(24))
    traffic_means = [peak_data["hourly_stats"].loc[h, ("traffic_density", "mean")] if h in peak_data["hourly_stats"].index else 0 for h in hours]
    fig.add_trace(go.Scatter(x=hours, y=traffic_means, name="Avg Traffic Density", line=dict(color="blue")), row=1, col=1)
    
    # Peak hours
    peak_hours = peak_data["peak_hours"]
    fig.add_trace(go.Bar(x=peak_hours.index, y=peak_hours.values, name="Peak Hour Frequency", marker_color="red"), row=1, col=2)
    
    # Delay patterns
    dep_delays = [peak_data["hourly_stats"].loc[h, ("airline_avg_dep_delay", "mean")] if h in peak_data["hourly_stats"].index else 0 for h in hours]
    arr_delays = [peak_data["hourly_stats"].loc[h, ("airline_avg_arr_delay", "mean")] if h in peak_data["hourly_stats"].index else 0 for h in hours]
    fig.add_trace(go.Scatter(x=hours, y=dep_delays, name="Avg Departure Delay", line=dict(color="orange")), row=2, col=1)
    fig.add_trace(go.Scatter(x=hours, y=arr_delays, name="Avg Arrival Delay", line=dict(color="green")), row=2, col=1)
    
    # Top congested slots
    top_slots = peak_data["peak_slots"].head(10)
    slot_labels = [slot.strftime("%H:%M") for slot in top_slots.index]
    fig.add_trace(go.Bar(x=slot_labels, y=top_slots["traffic_density"], name="Traffic Density", marker_color="purple"), row=2, col=2)
    
    fig.update_layout(height=800, title_text="Peak Time Analysis Dashboard")
    fig.update_xaxes(title_text="Hour of Day", row=1, col=1)
    fig.update_xaxes(title_text="Hour", row=1, col=2)
    fig.update_xaxes(title_text="Hour of Day", row=2, col=1)
    fig.update_xaxes(title_text="Time Slot", row=2, col=2)
    
    return fig

def create_runway_constraints_chart(runway_data):
    """Create runway constraint analysis visualization"""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Runway Utilization by Hour", "Capacity Analysis", "Bottleneck Slots", "Utilization Heatmap"),
        specs=[[{"type": "bar"}, {"type": "bar"}], [{"type": "bar"}, {"type": "heatmap"}]]
    )
    
    # Runway utilization by hour
    capacity_df = runway_data["capacity_analysis"]
    fig.add_trace(go.Bar(
        x=capacity_df["runway"], 
        y=capacity_df["avg_utilization"], 
        name="Avg Utilization",
        marker_color="lightblue"
    ), row=1, col=1)
    
    fig.add_trace(go.Bar(
        x=capacity_df["runway"], 
        y=capacity_df["peak_utilization"], 
        name="Peak Utilization",
        marker_color="red"
    ), row=1, col=1)
    
    # Capacity analysis
    fig.add_trace(go.Bar(
        x=capacity_df["runway"], 
        y=capacity_df["over_capacity_slots"], 
        name="Over-Capacity Slots",
        marker_color="orange"
    ), row=1, col=2)
    
    # Bottlenecks
    bottlenecks = runway_data["bottlenecks"].head(8)
    bottleneck_labels = [slot.strftime("%H:%M") for slot in bottlenecks.index]
    fig.add_trace(go.Bar(
        x=bottleneck_labels, 
        y=bottlenecks["runway_utilization"], 
        name="Bottleneck Utilization",
        marker_color="darkred"
    ), row=2, col=1)
    
    fig.update_layout(height=800, title_text="Runway Constraints Analysis")
    return fig

def create_cascading_disruption_chart(cascade_data):
    """Create cascading disruption visualization"""
    if cascade_data["total_affected_flights"] == 0:
        fig = go.Figure()
        fig.add_annotation(text="No cascading disruptions detected", 
                          xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        return fig
    
    disruption_df = cascade_data["disruption_details"]
    
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Delay Propagation Timeline", "Affected Airlines", "Runway Impact", "Delay Distribution"),
        specs=[[{"type": "scatter"}, {"type": "bar"}], [{"type": "bar"}, {"type": "histogram"}]]
    )
    
    # Timeline
    fig.add_trace(go.Scatter(
        x=disruption_df["slot"],
        y=disruption_df["cascaded_delay"],
        mode="markers+lines",
        marker=dict(size=disruption_df["original_traffic"]*5, color="red"),
        name="Cascaded Delays"
    ), row=1, col=1)
    
    # Airlines affected
    airline_delays = disruption_df.groupby("airline")["cascaded_delay"].sum().sort_values(ascending=False)
    fig.add_trace(go.Bar(
        x=airline_delays.index,
        y=airline_delays.values,
        name="Total Delay by Airline",
        marker_color="orange"
    ), row=1, col=2)
    
    # Runway impact
    runway_delays = disruption_df.groupby("runway")["cascaded_delay"].sum()
    fig.add_trace(go.Bar(
        x=runway_delays.index,
        y=runway_delays.values,
        name="Total Delay by Runway",
        marker_color="blue"
    ), row=2, col=1)
    
    # Delay distribution
    fig.add_trace(go.Histogram(
        x=disruption_df["cascaded_delay"],
        nbinsx=20,
        name="Delay Distribution",
        marker_color="green"
    ), row=2, col=2)
    
    fig.update_layout(height=800, title_text=f"Cascading Disruption Analysis - {cascade_data['total_affected_flights']} Flights Affected")
    return fig

# -----------------------------
# Default Configuration
# -----------------------------
DEFAULT_CONFIG = {
    "features_csv": "synthetic_flight_data_mumbai_features.csv",
    "dep_model_path": "rf_dep_delay_model.pkl",
    "arr_model_path": "rf_arr_delay_model.pkl",
    "window_slots": 2,
    "runway_capacity": 3,
    "slot_capacity": 6,
    "lambda_cascade": 0.2,
    "lambda_adjacent": 0.1,
    "max_flights": 200,
    "objective": "Departure",
    "alpha": 0.5
}

# -----------------------------
# Enhanced Streamlit UI
# -----------------------------
st.set_page_config(page_title="Mumbai Advanced Slot Planner", layout="wide")

# Custom CSS for better styling
st.markdown("""
<style>
.metric-card {
    background-color: #f0f2f6;
    padding: 1rem;
    border-radius: 0.5rem;
    border-left: 5px solid #1f77b4;
    margin: 0.5rem 0;
}
.alert-high { border-left-color: #d62728 !important; }
.alert-medium { border-left-color: #ff7f0e !important; }
.alert-low { border-left-color: #2ca02c !important; }
</style>
""", unsafe_allow_html=True)

st.title("✈️ Mumbai Airport - Advanced Slot Optimization System")
st.markdown("*AI-Powered Flight Schedule Optimization with Disruption Analysis*")

# Load data/models
try:
    ctx = load_context(DEFAULT_CONFIG["features_csv"])
    dep_model, arr_model = load_models(DEFAULT_CONFIG["dep_model_path"], DEFAULT_CONFIG["arr_model_path"])
    data_ok = True
    
    # System status indicators
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("✅ System Status", "OPERATIONAL", delta="All systems online")
    with col2:
        st.metric("📊 Data Coverage", f"{len(ctx['df'])} flights", delta="Historical data loaded")
    with col3:
        st.metric("🛫 Runways", f"{len(ctx['runways'])}", delta="Active runways")
    with col4:
        st.metric("🤖 AI Models", "2 Active", delta="Delay prediction ready")
    
except Exception as e:
    st.error(f"❌ System Error: {e}")
    st.info("Please ensure all required files are available: CSV data and model files (.pkl)")
    data_ok = False

if data_ok:
    # Enhanced navigation tabs
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "🔍 Smart Query", "📈 Peak Analysis", "🛤️ Runway Constraints", 
        "⚡ Disruption Analysis", "📊 Impact Assessment", "🎯 Schedule Optimization"
    ])
    
    # Tab 1: Enhanced Smart Query Interface
    with tab1:
        col_chat, col_results = st.columns([1, 1])
        
        with col_chat:
            st.markdown("### 🤖 AI Flight Assistant")
            st.markdown("Ask complex questions about flight operations, delays, and optimizations!")
            
            # Enhanced example queries
            st.markdown("**💡 Advanced Query Examples:**")
            advanced_examples = [
                "Analyze peak times and identify bottlenecks for tomorrow",
                "What are the runway constraints during morning rush hours?",
                "Show cascading effects if flight AI-101 is delayed by 45 minutes",
                "Identify high-impact flights for the next 4 hours",
                "Optimize the schedule to minimize total delays",
                "Which slots have the highest disruption potential?",
                "Compare runway utilization between morning and evening",
                "Find the best slot for SpiceJet considering traffic patterns"
            ]
            
            selected_example = st.selectbox("Select a query:", ["Custom Query"] + advanced_examples)
            
            if selected_example != "Custom Query":
                user_query = selected_example
            else:
                user_query = st.text_area(
                    "**Your Advanced Query:**", 
                    value="",
                    placeholder="Ask about peak times, runway constraints, disruptions, optimization...",
                    height=100
                )
            
            analyze_button = st.button("🚀 Analyze", type="primary", use_container_width=True)
        
        with col_results:
            st.markdown("### 📊 Analysis Results")
            
            if analyze_button and user_query:
                with st.spinner("🤖 AI is analyzing your query..."):
                    try:
                        parsed = llm_structured_parse(user_query)
                        intent = parsed.get("intent", "busiest_slots")
                        
                        if intent == "peak_analysis":
                            peak_data = analyze_peak_times(ctx, parsed.get("day_name"))
                            
                            st.success("📈 **Peak Time Analysis Complete**")
                            
                            # Key metrics
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("Peak Traffic Threshold", f"{peak_data['threshold']:.2f}")
                            with col2:
                                st.metric("Peak Hours Identified", len(peak_data['peak_hours']))
                            with col3:
                                st.metric("Congested Slots", len(peak_data['peak_slots']))
                            
                            # Show top congested times
                            st.markdown("**🔥 Most Congested Slots:**")
                            display_peaks = peak_data['peak_slots'].head(10).copy()
                            display_peaks.index = display_peaks.index.strftime('%H:%M')
                            st.dataframe(display_peaks, use_container_width=True)
                            
                            # Visualization
                            try:
                                fig = create_peak_analysis_chart(peak_data)
                                st.plotly_chart(fig, use_container_width=True)
                            except Exception as viz_error:
                                st.warning(f"Visualization error: {viz_error}")
                        
                        elif intent == "runway_constraints":
                            runway_data = analyze_runway_constraints(ctx)
                            
                            st.success("🛤️ **Runway Constraints Analysis**")
                            
                            # Capacity overview
                            capacity_df = runway_data["capacity_analysis"]
                            st.markdown("**Runway Capacity Status:**")
                            
                            for _, row in capacity_df.iterrows():
                                utilization = row['avg_utilization']
                                status = "🔴 HIGH" if utilization > 0.8 else "🟡 MEDIUM" if utilization > 0.5 else "🟢 LOW"
                                st.markdown(f"**{row['runway']}**: {status} - {utilization:.2f} avg utilization, {row['over_capacity_slots']} over-capacity slots")
                            
                            st.dataframe(capacity_df, use_container_width=True)
                            
                            # Bottlenecks
                            st.markdown("**⚠️ Current Bottlenecks:**")
                            bottlenecks = runway_data["bottlenecks"].head(5)
                            bottlenecks.index = bottlenecks.index.strftime('%H:%M')
                            st.dataframe(bottlenecks, use_container_width=True)
                        
                        elif intent == "cascading_analysis":
                            initial_delay = 30  # Default
                            delay_match = re.search(r"(\d+)\s*minute", user_query.lower())
                            if delay_match:
                                initial_delay = int(delay_match.group(1))
                            
                            cascade_data = analyze_cascading_disruptions(ctx, dep_model, arr_model, initial_delay)
                            
                            st.success("⚡ **Cascading Disruption Analysis**")
                            
                            # Impact summary
                            summary = cascade_data
                            col1, col2, col3, col4 = st.columns(4)
                            with col1:
                                st.metric("Affected Flights", summary["total_affected_flights"])
                            with col2:
                                st.metric("Total Delay", f"{summary['total_delay_minutes']:.1f} min")
                            with col3:
                                st.metric("Average Delay", f"{summary['average_delay']:.1f} min")
                            with col4:
                                st.metric("Initial Delay", f"{summary['initial_delay']} min")
                            
                            if summary["total_affected_flights"] > 0:
                                st.markdown("**🔗 Disruption Chain:**")
                                disruption_df = summary["disruption_details"]
                                display_disruption = disruption_df.copy()
                                display_disruption['slot'] = display_disruption['slot'].dt.strftime('%H:%M')
                                st.dataframe(display_disruption, use_container_width=True, height=300)
                                
                                # Create visualization
                                try:
                                    fig = create_cascading_disruption_chart(cascade_data)
                                    st.plotly_chart(fig, use_container_width=True)
                                except Exception:
                                    st.info("Visualization temporarily unavailable")
                            else:
                                st.info("✅ No significant cascading disruptions detected")
                        
                        elif intent == "impact_analysis":
                            impact_data = identify_high_impact_flights(ctx, dep_model, arr_model)
                            
                            st.success("🎯 **High-Impact Flight Analysis**")
                            
                            summary = impact_data["summary"]
                            col1, col2, col3, col4 = st.columns(4)
                            with col1:
                                st.metric("Flights Analyzed", summary["total_flights_analyzed"])
                            with col2:
                                st.metric("High-Impact Flights", summary["high_impact_count"])
                            with col3:
                                st.metric("High-Impact %", f"{summary['high_impact_percentage']:.1f}%")
                            with col4:
                                st.metric("Avg Impact Score", f"{summary['avg_impact_score']:.3f}")
                            
                            # Show high-impact flights
                            high_impact = impact_data["high_impact_flights"]
                            if len(high_impact) > 0:
                                st.markdown("**⚠️ High-Impact Flights Requiring Attention:**")
                                display_impact = high_impact.copy()
                                display_impact['slot'] = display_impact['slot'].dt.strftime('%H:%M')
                                st.dataframe(display_impact, use_container_width=True)
                            else:
                                st.info("✅ No high-impact flights identified in current window")
                            
                            # Risk distribution
                            all_flights = impact_data["all_flights_impact"]
                            risk_counts = all_flights["risk_level"].value_counts()
                            st.markdown("**📊 Risk Level Distribution:**")
                            for risk, count in risk_counts.items():
                                color = "🔴" if risk == "HIGH" else "🟡" if risk == "MEDIUM" else "🟢"
                                st.markdown(f"{color} **{risk}**: {count} flights")
                        
                        elif intent == "schedule_optimization":
                            window_hours = 6
                            time_match = re.search(r"(\d+)\s*hour", user_query.lower())
                            if time_match:
                                window_hours = int(time_match.group(1))
                            
                            opt_data = optimize_flight_schedule(ctx, dep_model, arr_model, window_hours)
                            
                            st.success("🎯 **Schedule Optimization Complete**")
                            
                            if "optimized_schedule" in opt_data:
                                summary = opt_data["summary"]
                                col1, col2, col3, col4 = st.columns(4)
                                with col1:
                                    st.metric("Flights Optimized", summary["total_flights"])
                                with col2:
                                    st.metric("Improvements Found", summary["flights_improved"])
                                with col3:
                                    st.metric("Total Delay Reduction", f"{summary['total_delay_reduction']:.1f} min")
                                with col4:
                                    st.metric("Avg Improvement", f"{summary['avg_improvement_per_flight']:.1f} min")
                                
                                # Show optimization results
                                optimized = opt_data["optimized_schedule"]
                                improved_flights = optimized[optimized["delay_improvement"] > 0]
                                
                                if len(improved_flights) > 0:
                                    st.markdown("**✅ Recommended Schedule Changes:**")
                                    display_opt = improved_flights.head(15).copy()
                                    display_opt['original_slot'] = display_opt['original_slot'].dt.strftime('%H:%M')
                                    display_opt['optimized_slot'] = display_opt['optimized_slot'].dt.strftime('%H:%M')
                                    st.dataframe(display_opt[[
                                        'airline', 'original_slot', 'optimized_slot', 
                                        'original_runway', 'optimized_runway', 'delay_improvement'
                                    ]], use_container_width=True)
                                else:
                                    st.info("✅ Current schedule is already optimized - no improvements found")
                            else:
                                st.info(opt_data.get("message", "No optimization performed"))
                        
                        else:
                            # Fall back to original functionality for other intents
                            dt = parse_when_to_timestamp(parsed.get("datetime_text"))
                            airline = parsed.get("airline")
                            day_name = parsed.get("day_name")
                            top_n = parsed.get("top_n") or 10
                            window_min = parsed.get("window_min") or 60
                            
                            if intent == "best_slot_for_flight":
                                best, cands = best_slot_for_flight(
                                    ctx, dep_model, arr_model, airline, dt, window_min, 
                                    DEFAULT_CONFIG["objective"], DEFAULT_CONFIG["alpha"]
                                )
                                
                                st.success(f"🎯 **Best Recommendation:**")
                                st.markdown(f"""
                                **Time:** {best['slot'].strftime('%Y-%m-%d %H:%M')}  
                                **Runway:** {best['runway']}  
                                **Airline:** {best['airline']}  
                                **Predicted Departure Delay:** {best['pred_dep_delay']} minutes  
                                **Predicted Arrival Delay:** {best['pred_arr_delay']} minutes
                                """)
                                
                                st.markdown(f"**📋 All Candidates ({best['candidates_checked']} checked):**")
                                display_df = cands[['slot', 'runway', 'pred_dep_delay', 'pred_arr_delay', 'score']].copy()
                                display_df['slot'] = display_df['slot'].dt.strftime('%Y-%m-%d %H:%M')
                                st.dataframe(display_df, use_container_width=True, height=400)
                            
                            elif intent == "busiest_slots":
                                table = busiest_slots(ctx, day_name, top_n)
                                day_text = f" on {day_name}" if day_name else ""
                                st.info(f"📊 **Busiest Slots{day_text}:**")
                                display_df = table.copy()
                                display_df['slot'] = pd.to_datetime(display_df['slot']).dt.strftime('%Y-%m-%d %H:%M')
                                st.dataframe(display_df, use_container_width=True, height=400)
                            
                            elif intent == "optimal_times":
                                horizon_hours = 12
                                m = re.search(r"next\s+(\d+)\s*hour", user_query.lower())
                                if m:
                                    horizon_hours = int(m.group(1))
                                
                                df_opt = optimal_times(
                                    ctx, dep_model, arr_model, airline, horizon_hours, 
                                    min(10, top_n), DEFAULT_CONFIG["objective"], DEFAULT_CONFIG["alpha"]
                                )
                                
                                st.success(f"⭐ **Top Recommended Time Slots** (next {horizon_hours} hours):")
                                display_df = df_opt.copy()
                                display_df['slot'] = display_df['slot'].dt.strftime('%Y-%m-%d %H:%M')
                                st.dataframe(display_df, use_container_width=True, height=400)
                        
                    except Exception as e:
                        st.error(f"❌ Analysis Error: {str(e)}")
                        st.info("Please try rephrasing your query or contact support.")
            else:
                st.info("👆 Select or enter a query to begin advanced analysis")
    
    # Tab 2: Peak Analysis Dashboard
    with tab2:
        st.markdown("### 📈 Peak Time & Traffic Analysis")
        
        col1, col2 = st.columns([1, 2])
        with col1:
            analysis_day = st.selectbox("Select Day", ["All Days"] + list(ctx["daily_patterns"].index.get_level_values(0).unique()))
            threshold = st.slider("Peak Traffic Threshold (Percentile)", 50, 95, 75, 5)
        
        if st.button("🔍 Analyze Peak Times", type="primary"):
            day_filter = None if analysis_day == "All Days" else analysis_day
            peak_data = analyze_peak_times(ctx, day_filter, threshold)
            
            with col2:
                st.markdown("**📊 Peak Time Summary**")
                col_a, col_b, col_c = st.columns(3)
                with col_a:
                    st.metric("Peak Hours", len(peak_data['peak_hours']))
                with col_b:
                    st.metric("Traffic Threshold", f"{peak_data['threshold']:.2f}")
                with col_c:
                    st.metric("Congested Slots", len(peak_data['peak_slots']))
            
            # Create and display visualization
            try:
                fig = create_peak_analysis_chart(peak_data)
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.warning(f"Visualization error: {e}")
                
                # Fallback: show data tables
                st.markdown("**Peak Hours Distribution:**")
                st.bar_chart(peak_data['peak_hours'])
                
                st.markdown("**Top Congested Time Slots:**")
                display_peaks = peak_data['peak_slots'].head(10)
                st.dataframe(display_peaks)
    
    # Tab 3: Runway Constraints
    with tab3:
        st.markdown("### 🛤️ Runway Capacity & Constraints Analysis")
        
        col1, col2 = st.columns([1, 2])
        with col1:
            analysis_window = st.slider("Analysis Window (Hours)", 6, 48, 24, 6)
            
        if st.button("🔍 Analyze Runway Constraints", type="primary"):
            runway_data = analyze_runway_constraints(ctx, analysis_window)
            
            with col2:
                st.markdown("**🛤️ Runway Status Overview**")
                capacity_df = runway_data["capacity_analysis"]
                for _, row in capacity_df.iterrows():
                    util = row['avg_utilization']
                    status_color = "🔴" if util > 0.8 else "🟡" if util > 0.5 else "🟢"
                    st.markdown(f"{status_color} **{row['runway']}**: {util:.2f} utilization")
            
            # Display detailed analysis
            st.markdown("**📊 Detailed Capacity Analysis:**")
            st.dataframe(runway_data["capacity_analysis"], use_container_width=True)
            
            st.markdown("**⚠️ Identified Bottlenecks:**")
            bottlenecks = runway_data["bottlenecks"].head(10)
            st.dataframe(bottlenecks, use_container_width=True)
            
            # Visualization
            try:
                fig = create_runway_constraints_chart(runway_data)
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.warning(f"Visualization temporarily unavailable: {e}")
    
    # Tab 4: Disruption Analysis
    with tab4:
        st.markdown("### ⚡ Cascading Disruption Analysis")
        
        col1, col2 = st.columns([1, 2])
        with col1:
            initial_delay = st.slider("Initial Delay (Minutes)", 10, 120, 30, 10)
            propagation = st.slider("Propagation Factor", 0.1, 1.0, 0.6, 0.1)
            
        if st.button("🔍 Analyze Disruption Chain", type="primary"):
            cascade_data = analyze_cascading_disruptions(ctx, dep_model, arr_model, initial_delay, propagation)
            
            with col2:
                st.markdown("**⚡ Disruption Impact Summary**")
                col_a, col_b, col_c = st.columns(3)
                with col_a:
                    st.metric("Affected Flights", cascade_data["total_affected_flights"])
                with col_b:
                    st.metric("Total Delay", f"{cascade_data['total_delay_minutes']:.1f} min")
                with col_c:
                    st.metric("Avg Delay", f"{cascade_data['average_delay']:.1f} min")
            
            if cascade_data["total_affected_flights"] > 0:
                st.markdown("**🔗 Disruption Propagation Chain:**")
                disruption_details = cascade_data["disruption_details"].copy()
                disruption_details['slot'] = disruption_details['slot'].dt.strftime('%H:%M')
                st.dataframe(disruption_details, use_container_width=True)
                
                # Network statistics
                network_stats = cascade_data["network_stats"]
                st.markdown("**📊 Network Analysis:**")
                st.markdown(f"- Flight network density: {network_stats['density']:.3f}")
                st.markdown(f"- Connected flights: {network_stats['edges']} connections")
                
                try:
                    fig = create_cascading_disruption_chart(cascade_data)
                    st.plotly_chart(fig, use_container_width=True)
                except Exception as e:
                    st.warning(f"Disruption visualization error: {e}")
            else:
                st.success("✅ No significant cascading disruptions detected with current parameters")
    
    # Tab 5: Impact Assessment
    with tab5:
        st.markdown("### 📊 High-Impact Flight Assessment")
        
        col1, col2 = st.columns([1, 2])
        with col1:
            impact_threshold = st.slider("High-Impact Threshold", 0.3, 1.0, 0.7, 0.05)
            
        if st.button("🎯 Assess Flight Impact", type="primary"):
            impact_data = identify_high_impact_flights(ctx, dep_model, arr_model, impact_threshold)
            
            with col2:
                summary = impact_data["summary"]
                st.markdown("**📈 Impact Assessment Results**")
                col_a, col_b, col_c = st.columns(3)
                with col_a:
                    st.metric("Total Flights", summary["total_flights_analyzed"])
                with col_b:
                    st.metric("High-Impact", summary["high_impact_count"])
                with col_c:
                    st.metric("Risk Percentage", f"{summary['high_impact_percentage']:.1f}%")
            
            # Risk level breakdown
            all_flights = impact_data["all_flights_impact"]
            risk_counts = all_flights["risk_level"].value_counts()
            
            st.markdown("**🚨 Risk Level Distribution:**")
            col_risk1, col_risk2, col_risk3 = st.columns(3)
            
            with col_risk1:
                high_count = risk_counts.get("HIGH", 0)
                st.markdown(f'<div class="metric-card alert-high"><h3>🔴 HIGH RISK</h3><h2>{high_count}</h2><p>flights requiring immediate attention</p></div>', unsafe_allow_html=True)
            
            with col_risk2:
                medium_count = risk_counts.get("MEDIUM", 0)
                st.markdown(f'<div class="metric-card alert-medium"><h3>🟡 MEDIUM RISK</h3><h2>{medium_count}</h2><p>flights needing monitoring</p></div>', unsafe_allow_html=True)
            
            with col_risk3:
                low_count = risk_counts.get("LOW", 0)
                st.markdown(f'<div class="metric-card alert-low"><h3>🟢 LOW RISK</h3><h2>{low_count}</h2><p>flights operating normally</p></div>', unsafe_allow_html=True)
            
            # High-impact flights details
            high_impact = impact_data["high_impact_flights"]
            if len(high_impact) > 0:
                st.markdown("**⚠️ High-Impact Flights Requiring Attention:**")
                display_impact = high_impact.copy()
                display_impact['slot'] = display_impact['slot'].dt.strftime('%H:%M')
                st.dataframe(display_impact[[
                    'slot', 'airline', 'runway', 'predicted_dep_delay', 
                    'predicted_arr_delay', 'impact_score', 'risk_level'
                ]], use_container_width=True)
                
                # Impact score distribution chart
                fig_impact = px.histogram(
                    all_flights, x='impact_score', color='risk_level',
                    title="Impact Score Distribution by Risk Level",
                    color_discrete_map={'HIGH': 'red', 'MEDIUM': 'orange', 'LOW': 'green'}
                )
                st.plotly_chart(fig_impact, use_container_width=True)
            else:
                st.success("✅ No high-impact flights identified - operations running smoothly!")
    
    # Tab 6: Schedule Optimization
    with tab6:
        st.markdown("### 🎯 Comprehensive Schedule Optimization")
        
        col1, col2 = st.columns([1, 2])
        with col1:
            opt_window = st.slider("Optimization Window (Hours)", 2, 12, 6, 1)
            max_iter = st.slider("Max Iterations", 50, 200, 100, 25)
            objective_type = st.selectbox("Optimization Objective", 
                                        ["Minimize Total Delays", "Minimize Departure Delays", "Minimize Arrival Delays"])
            
        if st.button("🚀 Optimize Schedule", type="primary"):
            with st.spinner("🤖 Optimizing flight schedule..."):
                opt_data = optimize_flight_schedule(ctx, dep_model, arr_model, opt_window, max_iter)
                
                if "optimized_schedule" in opt_data:
                    summary = opt_data["summary"]
                    
                    with col2:
                        st.markdown("**📊 Optimization Results**")
                        col_a, col_b, col_c = st.columns(3)
                        with col_a:
                            st.metric("Flights Analyzed", summary["total_flights"])
                        with col_b:
                            st.metric("Improvements Found", summary["flights_improved"])
                        with col_c:
                            st.metric("Total Delay Saved", f"{summary['total_delay_reduction']:.1f} min")
                    
                    # Optimization summary cards
                    col_opt1, col_opt2, col_opt3, col_opt4 = st.columns(4)
                    
                    with col_opt1:
                        st.markdown(f'''
                        <div class="metric-card">
                        <h4>⏰ Schedule Changes</h4>
                        <h3>{summary["slots_changed"]}</h3>
                        <p>time slots modified</p>
                        </div>
                        ''', unsafe_allow_html=True)
                    
                    with col_opt2:
                        st.markdown(f'''
                        <div class="metric-card">
                        <h4>🛤️ Runway Changes</h4>
                        <h3>{summary["runways_changed"]}</h3>
                        <p>runway reassignments</p>
                        </div>
                        ''', unsafe_allow_html=True)
                    
                    with col_opt3:
                        efficiency = (summary["flights_improved"] / summary["total_flights"]) * 100
                        st.markdown(f'''
                        <div class="metric-card">
                        <h4>📈 Efficiency Gain</h4>
                        <h3>{efficiency:.1f}%</h3>
                        <p>flights improved</p>
                        </div>
                        ''', unsafe_allow_html=True)
                    
                    with col_opt4:
                        st.markdown(f'''
                        <div class="metric-card">
                        <h4>⚡ Avg Improvement</h4>
                        <h3>{summary["avg_improvement_per_flight"]:.1f}</h3>
                        <p>minutes saved per flight</p>
                        </div>
                        ''', unsafe_allow_html=True)
                    
                    # Detailed optimization results
                    optimized = opt_data["optimized_schedule"]
                    improved_flights = optimized[optimized["delay_improvement"] > 0]
                    
                    if len(improved_flights) > 0:
                        st.markdown("**✅ Recommended Schedule Changes:**")
                        st.markdown("*Flights with the highest improvement potential are shown first*")
                        
                        display_opt = improved_flights.head(20).copy()
                        display_opt['original_slot'] = display_opt['original_slot'].dt.strftime('%H:%M')
                        display_opt['optimized_slot'] = display_opt['optimized_slot'].dt.strftime('%H:%M')
                        
                        # Color code the improvements
                        def highlight_improvements(val):
                            if pd.isna(val):
                                return ''
                            if isinstance(val, (int, float)) and val > 10:
                                return 'background-color: lightgreen'
                            elif isinstance(val, (int, float)) and val > 5:
                                return 'background-color: lightyellow'
                            return ''
                        
                        styled_df = display_opt[[
                            'airline', 'original_slot', 'optimized_slot', 
                            'original_runway', 'optimized_runway', 'delay_improvement',
                            'slot_changed', 'runway_changed'
                        ]].style.applymap(highlight_improvements, subset=['delay_improvement'])
                        
                        st.dataframe(styled_df, use_container_width=True)
                        
                        # Improvement distribution chart
                        fig_improvements = px.histogram(
                            improved_flights, x='delay_improvement',
                            title="Distribution of Delay Improvements",
                            nbins=20, color_discrete_sequence=['green']
                        )
                        fig_improvements.update_xaxes(title="Delay Reduction (minutes)")
                        fig_improvements.update_yaxes(title="Number of Flights")
                        st.plotly_chart(fig_improvements, use_container_width=True)
                        
                        # Before/After comparison
                        st.markdown("**📊 Before vs After Comparison:**")
                        
                        col_before, col_after = st.columns(2)
                        
                        with col_before:
                            st.markdown("**🔴 Original Schedule:**")
                            original_total_delay = (improved_flights['original_dep_delay'] + improved_flights['original_arr_delay']).sum()
                            st.metric("Total Predicted Delays", f"{original_total_delay:.1f} minutes")
                            
                            # Timeline of original delays
                            fig_before = px.scatter(
                                improved_flights, 
                                x='original_slot', 
                                y='original_dep_delay',
                                color='airline',
                                size='original_arr_delay',
                                title="Original Delay Timeline",
                                hover_data=['runway', 'original_arr_delay']
                            )
                            st.plotly_chart(fig_before, use_container_width=True)
                        
                        with col_after:
                            st.markdown("**🟢 Optimized Schedule:**")
                            optimized_total_delay = (improved_flights['optimized_dep_delay'] + improved_flights['optimized_arr_delay']).sum()
                            st.metric("Total Predicted Delays", f"{optimized_total_delay:.1f} minutes", 
                                     delta=f"-{original_total_delay - optimized_total_delay:.1f} minutes")
                            
                            # Timeline of optimized delays
                            fig_after = px.scatter(
                                improved_flights, 
                                x='optimized_slot', 
                                y='optimized_dep_delay',
                                color='airline',
                                size='optimized_arr_delay',
                                title="Optimized Delay Timeline",
                                hover_data=['optimized_runway', 'optimized_arr_delay']
                            )
                            st.plotly_chart(fig_after, use_container_width=True)
                        
                        # Export optimization results
                        st.markdown("**📤 Export Results:**")
                        col_export1, col_export2 = st.columns(2)
                        
                        with col_export1:
                            csv_data = display_opt.to_csv(index=False)
                            st.download_button(
                                label="📄 Download Optimization Report (CSV)",
                                data=csv_data,
                                file_name=f"flight_optimization_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                                mime="text/csv"
                            )
                        
                        with col_export2:
                            json_data = json.dumps(opt_data, indent=2, default=str)
                            st.download_button(
                                label="📋 Download Full Analysis (JSON)",
                                data=json_data,
                                file_name=f"optimization_analysis_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
                                mime="application/json"
                            )
                    
                    else:
                        st.success("✅ **Schedule Already Optimal!**")
                        st.info("Current flight schedule is already optimized. No significant improvements were found within the specified parameters.")
                        
                        # Show current performance metrics
                        st.markdown("**📊 Current Schedule Performance:**")
                        all_flights = optimized
                        avg_dep_delay = all_flights['original_dep_delay'].mean()
                        avg_arr_delay = all_flights['original_arr_delay'].mean()
                        
                        col_perf1, col_perf2, col_perf3 = st.columns(3)
                        with col_perf1:
                            st.metric("Avg Departure Delay", f"{avg_dep_delay:.1f} min")
                        with col_perf2:
                            st.metric("Avg Arrival Delay", f"{avg_arr_delay:.1f} min")
                        with col_perf3:
                            st.metric("Schedule Efficiency", "High ✅")
                
                else:
                    st.warning("⚠️ No flights found in the specified optimization window")
                    st.info(f"Try adjusting the optimization window or check if there are scheduled flights in the next {opt_window} hours.")

# Footer with system information
st.markdown("---")
col_footer1, col_footer2, col_footer3 = st.columns(3)

with col_footer1:
    st.markdown("**🛫 Mumbai Airport Smart Slot Planner**")
    st.markdown("*Advanced AI-powered flight optimization system*")

with col_footer2:
    st.markdown("**📊 System Capabilities:**")
    st.markdown("- Peak time analysis & prediction")
    st.markdown("- Runway constraint optimization") 
    st.markdown("- Cascading disruption modeling")
    st.markdown("- High-impact flight identification")
    st.markdown("- Comprehensive schedule optimization")

with col_footer3:
    st.markdown("**🤖 AI Features:**")
    st.markdown("- Natural language query processing")
    st.markdown("- Machine learning delay prediction")
    st.markdown("- Network analysis for disruptions")
    st.markdown("- Multi-objective optimization")
    st.markdown("- Real-time decision support")

# System status footer
if data_ok:
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st.markdown(f"*System Status: ✅ OPERATIONAL | Last Updated: {current_time} | Data Points: {len(ctx['df']):,} flights*")
else:
    st.markdown("*System Status: ❌ DATA LOADING ERROR*")
