import os
import glob
import pandas as pd


# Load one converted CSV flight file
def load_csv_flight(file_path, data_source):
    df = pd.read_csv(file_path)

    # Normalize column names
    df.columns = [c.lower().strip() for c in df.columns]

    # Ensure flight_id exists
    if "flight_id" not in df.columns:
        df["flight_id"] = os.path.basename(file_path)

    # Add source label
    df["data_source"] = data_source

    # Convert time if present
    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"], errors="coerce")

    # Standardize altitude fields
    if "gps_alt" not in df.columns and "alt" in df.columns:
        df["gps_alt"] = df["alt"]

    # Create numeric time in seconds from start of flight
    if "time" in df.columns and df["time"].notna().any():
        df = df.sort_values("time").reset_index(drop=True)
        df["time_sec"] = (df["time"] - df["time"].iloc[0]).dt.total_seconds()
    else:
        df["time_sec"] = range(len(df))

    # Basic required columns
    required = ["lat", "lon", "gps_alt", "flight_id", "time_sec", "data_source"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{file_path} is missing required columns: {missing}")

    return df


# Load all simulator and real CSV files
def load_all_csv_flights(base_folder="data_csv"):
    all_flights = []

    for data_source in ["sim", "real"]:
        folder = os.path.join(base_folder, data_source)
        files = sorted(glob.glob(os.path.join(folder, "*.csv")))

        if not files:
            print(f"Warning: no CSV files found in {folder}")
            continue

        for file_path in files:
            print(f"Loading {data_source}: {os.path.basename(file_path)}")
            df = load_csv_flight(file_path, data_source)
            all_flights.append(df)

    if not all_flights:
        raise ValueError(f"No CSV files found under {base_folder}/sim or {base_folder}/real")

    combined = pd.concat(all_flights, ignore_index=True)
    return combined
