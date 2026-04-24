import numpy as np


# Assign heuristic labels to each window
def assign_labels(feature_df):
    df = feature_df.copy()

    df["label"] = "normal"

    # Stall: speed dropping + descending, but not necessarily spinning
    stall_mask = (
        (df["speed_slope"] < -0.03) &
        (df["vario_mean"] < -0.1) &
        (df["turn_mean"].abs() < 8.0)
    )

    # Incipient spin: strong turn + strong sink
    spin_mask = (
        (df["turn_mean"].abs() > 8.0) &
        (df["vario_mean"] < -0.8) &
        (df["speed_mean"] > 5.0)
    )

    # Recovery: climb/sink improving and speed improving
    recovery_mask = (
        (df["vario_slope"] > 0.1) &
        (df["speed_slope"] > 0.05)
    )

    # Assign labels with chosen priority
    df.loc[stall_mask, "label"] = "stall_entry"
    df.loc[spin_mask, "label"] = "incipient_spin"
    df.loc[recovery_mask, "label"] = "recovery"

    print("stall_mask count:", stall_mask.sum())
    print("spin_mask count:", spin_mask.sum())
    print("recovery_mask count:", recovery_mask.sum())
    print(df["label"].value_counts())

    return df
