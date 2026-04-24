import os
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


# Save confusion matrix for best model
def save_confusion_matrix(best_model, best_model_name, holdout_results, test_df, feature_cols, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    y_true = test_df["label"]
    y_pred = holdout_results[best_model_name]["predictions"]

    labels = sorted(list(set(y_true) | set(y_pred)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    cm_df.to_csv(os.path.join(output_folder, "best_model_confusion_matrix.csv"))

    return cm_df


# Extract event start times by grouping consecutive labeled windows
def extract_events(df, label_name):
    events = []

    for flight_id, flight_df in df.groupby("flight_id"):
        flight_df = flight_df.sort_values("start_time_sec").reset_index(drop=True)

        in_event = False
        start_time = None

        for _, row in flight_df.iterrows():
            if row["label"] == label_name:
                if not in_event:
                    in_event = True
                    start_time = row["start_time_sec"]
            else:
                if in_event:
                    events.append({
                        "flight_id": flight_id,
                        "target_label": label_name,
                        "event_start_sec": start_time
                    })
                    in_event = False

        # Close event if flight ends while still inside one
        if in_event:
            events.append({
                "flight_id": flight_id,
                "target_label": label_name,
                "event_start_sec": start_time
            })

    return pd.DataFrame(events)


# Compute latency per event with a bounded detection window
def compute_event_latency(events_df, predictions_df, label_name, max_detection_delay=10.0):
    rows = []

    if events_df.empty:
        return pd.DataFrame(columns=[
            "flight_id",
            "target_label",
            "event_start_sec",
            "pred_onset_sec",
            "latency_sec",
            "detected"
        ])

    for _, event in events_df.iterrows():
        flight_id = event["flight_id"]
        event_start = event["event_start_sec"]

        flight_preds = predictions_df[predictions_df["flight_id"] == flight_id].copy()
        flight_preds = flight_preds.sort_values("start_time_sec")

        # Only count detections that happen soon after the event starts
        detected_rows = flight_preds[
            (flight_preds["pred_label"] == label_name) &
            (flight_preds["start_time_sec"] >= event_start) &
            (flight_preds["start_time_sec"] <= event_start + max_detection_delay)
        ]

        if detected_rows.empty:
            rows.append({
                "flight_id": flight_id,
                "target_label": label_name,
                "event_start_sec": event_start,
                "pred_onset_sec": None,
                "latency_sec": None,
                "detected": False
            })
            continue

        pred_onset = detected_rows.iloc[0]["start_time_sec"]
        latency_sec = pred_onset - event_start

        rows.append({
            "flight_id": flight_id,
            "target_label": label_name,
            "event_start_sec": event_start,
            "pred_onset_sec": pred_onset,
            "latency_sec": latency_sec,
            "detected": True
        })

    return pd.DataFrame(rows)

# Summarize event latency table
def summarize_latency(latency_df, target_label):
    if latency_df.empty:
        return pd.DataFrame([{
            "target_label": target_label,
            "num_true_events": 0,
            "num_detected_events": 0,
            "num_missed_events": 0,
            "mean_latency_sec": None,
            "median_latency_sec": None,
            "std_latency_sec": None,
            "min_latency_sec": None,
            "max_latency_sec": None,
        }])

    detected_df = latency_df[latency_df["detected"] == True].copy()

    return pd.DataFrame([{
        "target_label": target_label,
        "num_true_events": len(latency_df),
        "num_detected_events": int((latency_df["detected"] == True).sum()),
        "num_missed_events": int((latency_df["detected"] == False).sum()),
        "mean_latency_sec": detected_df["latency_sec"].mean() if not detected_df.empty else None,
        "median_latency_sec": detected_df["latency_sec"].median() if not detected_df.empty else None,
        "std_latency_sec": detected_df["latency_sec"].std() if not detected_df.empty else None,
        "min_latency_sec": detected_df["latency_sec"].min() if not detected_df.empty else None,
        "max_latency_sec": detected_df["latency_sec"].max() if not detected_df.empty else None,
    }])


# Save event-based latency outputs
def save_latency_outputs(best_model_name, holdout_results, test_df, output_folder, max_detection_delay=10.0):
    os.makedirs(output_folder, exist_ok=True)

    predictions = holdout_results[best_model_name]["predictions"]

    # Build one dataframe with truth + predictions + timing info
    predictions_df = test_df.copy().reset_index(drop=True)
    predictions_df["pred_label"] = predictions

    # Extract consecutive true events
    stall_events = extract_events(predictions_df, "stall_entry")
    spin_events = extract_events(predictions_df, "incipient_spin")

    # Compute event-based latencies within a bounded detection window
    latency_stall = compute_event_latency(
        stall_events,
        predictions_df,
        "stall_entry",
        max_detection_delay=max_detection_delay
    )

    latency_spin = compute_event_latency(
        spin_events,
        predictions_df,
        "incipient_spin",
        max_detection_delay=max_detection_delay
    )

    latency_stall.to_csv(os.path.join(output_folder, "latency_stall_entry.csv"), index=False)
    latency_spin.to_csv(os.path.join(output_folder, "latency_incipient_spin.csv"), index=False)

    summary_df = pd.concat([
        summarize_latency(latency_stall, "stall_entry"),
        summarize_latency(latency_spin, "incipient_spin"),
    ], ignore_index=True)

    summary_df.to_csv(os.path.join(output_folder, "latency_summary.csv"), index=False)

    return latency_stall, latency_spin, summary_df
