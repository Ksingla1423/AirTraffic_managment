import pandas as pd
import numpy as np

# Load the Mumbai dataset
df = pd.read_csv("synthetic_flight_data_mumbai.csv", parse_dates=["scheduled_dep", "scheduled_arr", "slot_start", "slot_end", "actual_dep", "actual_arr"])

# ---------- Feature Engineering ----------

# 1. Traffic density per 15-min slot
df["slot_15min"] = df["scheduled_dep"].dt.floor("15min")
traffic_density = df.groupby("slot_15min")["flight_id"].count().rename("traffic_density")
df = df.merge(traffic_density, on="slot_15min", how="left")

# 2. Runway utilization per 15-min slot
runway_util = df.groupby(["slot_15min", "runway"])["flight_id"].count().rename("runway_utilization").reset_index()
df = df.merge(runway_util, on=["slot_15min", "runway"], how="left")

# 3. Historical airline avg delays
airline_delays = df.groupby("airline")[["dep_delay", "arr_delay"]].mean().reset_index()
airline_delays = airline_delays.rename(columns={"dep_delay": "airline_avg_dep_delay", "arr_delay": "airline_avg_arr_delay"})
df = df.merge(airline_delays, on="airline", how="left")

# 4. Day of week & time of day
df["day_of_week"] = df["scheduled_dep"].dt.day_name()
df["hour"] = df["scheduled_dep"].dt.hour
df["time_period"] = pd.cut(
    df["hour"],
    bins=[0, 6, 12, 18, 24],
    labels=["Night", "Morning", "Afternoon", "Evening"],
    right=False
)

# 5. Cascading delay impact (check flights within 30min after a delayed dep on same runway)
df["cascading_impact"] = 0
for idx, row in df.iterrows():
    if row["dep_delay"] > 20:  # significant delay
        impacted = df[
            (df["runway"] == row["runway"]) &
            (df["scheduled_dep"] > row["scheduled_dep"]) &
            (df["scheduled_dep"] <= row["scheduled_dep"] + pd.Timedelta(minutes=30))
        ].index
        df.loc[impacted, "cascading_impact"] += 1

# ---------- Save enriched dataset ----------
file_path_features = "synthetic_flight_data_mumbai_features.csv"
df.to_csv(file_path_features, index=False)

# Display basic information about the dataset
print("Synthetic Flight Data - Mumbai (with Features)")
print("=" * 50)
print(f"Dataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print("\nFirst 5 rows:")
print(df.head())

print(f"\nFeatures saved to: {file_path_features}")
