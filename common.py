import numpy as np

CAT = ["train_type", "season", "zone", "source_station_category",
       "destination_station_category", "traction_type"]
RAW = ["month", "day_of_week", "departure_hour", "is_weekend", "is_peak_hour",
       "is_festival_season", "distance_km", "num_scheduled_stops",
       "scheduled_travel_hours", "is_electrified", "is_monsoon_season", "is_fog_risk",
       "zone_congestion_index", "maintenance_score", "seat_utilisation_pct",
       "is_special_train", "route_historical_ontime_pct"]
NEW = ["scheduled_speed", "stops_per_100km", "month_sin", "month_cos",
       "hour_sin", "hour_cos"]
NUM = RAW + NEW
RISK = ["Low", "Medium", "High"]


def add_features(df):
    df = df.copy()
    df["scheduled_speed"] = df.distance_km / df.scheduled_travel_hours
    df["stops_per_100km"] = df.num_scheduled_stops / df.distance_km * 100
    for name, col, period in [("month", "month", 12), ("hour", "departure_hour", 24)]:
        df[f"{name}_sin"] = np.sin(2 * np.pi * df[col] / period)
        df[f"{name}_cos"] = np.cos(2 * np.pi * df[col] / period)
    return df
