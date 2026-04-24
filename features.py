import numpy as np
import pandas as pd


# Compute slope using a simple linear fit
def compute_slope(values):
    values = np.asarray(values, dtype=float)
    mask = ~np.isnan(values)

    if mask.sum() < 2:
        return np.nan

    x = np.arange(len(values))[mask]
    y = values[mask]

    return np.polyfit(x, y, 1)[0]


# Compute summary stats for one signal in one window
def window_stats(values, prefix):
    return {
        f"{prefix}_mean": np.nanmean(values),
        f"{prefix}_var": np.nanvar(values),
        f"{prefix}_min": np.nanmin(values),
        f"{prefix}_max": np.nanmax(values),
        f"{prefix}_slope": compute_slope(values),
    }


# Extract sliding-window features for one flight
def extract_features_for_flight(df, window_sec=2.0, step_sec=0.5, fs=10):
    df = df.copy().sort_values("time_sec").reset_index(drop=True)

    window_size = int(window_sec * fs)
    step_size = int(step_sec * fs)

    if len(df) < window_size:
        return pd.DataFrame()

    rows = []

    for start in range(0, len(df) - window_size + 1, step_size):
        end = start + window_size
        w = df.iloc[start:end]

        feat = {}
        feat.update(window_stats(w["speed"].values, "speed"))
        feat.update(window_stats(w["vario"].values, "vario"))
        feat.update(window_stats(w["turn_rate"].values, "turn"))
        feat.update(window_stats(w["pitch_proxy"].values, "pitch"))

        feat["start_time_sec"] = w["time_sec"].iloc[0]
        feat["end_time_sec"] = w["time_sec"].iloc[-1]
        feat["flight_id"] = w["flight_id"].iloc[0]

        # Preserve whether this window came from simulator or real data
        if "data_source" in w.columns:
            feat["data_source"] = w["data_source"].iloc[0]
        else:
            feat["data_source"] = "unknown"

        # Keep actual timestamps too if available
        if "time" in w.columns:
            feat["start_time"] = w["time"].iloc[0]
            feat["end_time"] = w["time"].iloc[-1]

        rows.append(feat)

    return pd.DataFrame(rows)


# Extract features for every flight
def extract_all_features(all_df, window_sec=2.0, step_sec=0.5, fs=10):
    output = []

    for flight_id, flight_df in all_df.groupby("flight_id"):
        feat_df = extract_features_for_flight(flight_df, window_sec, step_sec, fs)
        if not feat_df.empty:
            output.append(feat_df)

    return pd.concat(output, ignore_index=True)
