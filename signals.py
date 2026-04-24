import numpy as np
import pandas as pd


# Compute distance in meters between two lat/lon points
def haversine_m(lat1, lon1, lat2, lon2):
    r = 6371000.0

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

    return r * c


# Compute bearing in degrees between consecutive points
def bearing_deg(lat1, lon1, lat2, lon2):
    lat1 = np.radians(lat1)
    lat2 = np.radians(lat2)
    dlon = np.radians(lon2 - lon1)

    x = np.sin(dlon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)

    bearing = np.degrees(np.arctan2(x, y))
    return (bearing + 360.0) % 360.0


# Unwrap heading so 359 -> 0 does not create a false spike
def unwrap_degrees(angle_series):
    return np.degrees(np.unwrap(np.radians(angle_series)))


# Compute derived signals for one flight
def compute_signals_for_flight(df):
    df = df.copy().sort_values("time_sec").reset_index(drop=True)

    df["dt"] = df["time_sec"].diff()
    df.loc[df["dt"] <= 0, "dt"] = np.nan

    n = len(df)

    distance_m = np.full(n, np.nan)
    heading = np.full(n, np.nan)

    if n > 1:
        distance_m[1:] = haversine_m(
            df["lat"].values[:-1],
            df["lon"].values[:-1],
            df["lat"].values[1:],
            df["lon"].values[1:]
        )

        heading[1:] = bearing_deg(
            df["lat"].values[:-1],
            df["lon"].values[:-1],
            df["lat"].values[1:],
            df["lon"].values[1:]
        )

    df["distance_m"] = distance_m
    df["speed"] = df["distance_m"] / df["dt"]

    # Prefer pressure altitude if available
    alt_col = "pressure_alt" if "pressure_alt" in df.columns else "gps_alt"
    df["vario"] = df[alt_col].diff() / df["dt"]

    df["heading"] = heading

    filled_heading = pd.Series(df["heading"]).ffill().bfill().fillna(0.0).values
    df["heading_unwrapped"] = unwrap_degrees(filled_heading)
    df["turn_rate"] = pd.Series(df["heading_unwrapped"]).diff() / df["dt"]

    df["pitch_proxy"] = np.arctan2(df["vario"], df["speed"] + 1e-6)

    # Light smoothing
    for col in ["speed", "vario", "turn_rate", "pitch_proxy"]:
        df[col] = df[col].rolling(window=3, center=True, min_periods=1).mean()

    return df


# Apply signal computation flight by flight
def compute_all_signals(all_df):
    output = []

    for flight_id, flight_df in all_df.groupby("flight_id"):
        processed = compute_signals_for_flight(flight_df)
        output.append(processed)

    return pd.concat(output, ignore_index=True)
