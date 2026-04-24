import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_fscore_support


# Make plot folder
def ensure_plot_folder(output_folder):
    plot_folder = os.path.join(output_folder, "plots")
    os.makedirs(plot_folder, exist_ok=True)
    return plot_folder


# Make presentation plot folder
def ensure_presentation_plot_folder(output_folder):
    plot_folder = os.path.join(output_folder, "presentation_plots")
    os.makedirs(plot_folder, exist_ok=True)
    return plot_folder


# Plot overall class counts
def plot_label_counts(dataset, output_folder):
    plot_folder = ensure_plot_folder(output_folder)

    counts = dataset["label"].value_counts().sort_values(ascending=False)

    plt.figure(figsize=(8, 5))
    counts.plot(kind="bar")
    plt.title("Class Distribution")
    plt.xlabel("Label")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_folder, "label_counts.png"))
    plt.close()


# Plot class counts split by sim vs real
def plot_label_counts_by_source(dataset, output_folder):
    plot_folder = ensure_plot_folder(output_folder)

    counts = (
        dataset.groupby(["data_source", "label"])
        .size()
        .unstack(fill_value=0)
    )

    counts.plot(kind="bar", figsize=(9, 5))
    plt.title("Class Distribution by Data Source")
    plt.xlabel("Data Source")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_folder, "label_counts_by_source.png"))
    plt.close()


# Plot number of windows per flight
def plot_windows_per_flight(dataset, output_folder):
    plot_folder = ensure_plot_folder(output_folder)

    counts = dataset["flight_id"].value_counts().sort_values(ascending=False)

    plt.figure(figsize=(10, 5))
    counts.plot(kind="bar")
    plt.title("Windows Per Flight")
    plt.xlabel("Flight ID")
    plt.ylabel("Number of Windows")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_folder, "windows_per_flight.png"))
    plt.close()


# Plot number of flights by source
def plot_flights_by_source(dataset, output_folder):
    plot_folder = ensure_plot_folder(output_folder)

    flight_counts = (
        dataset[["flight_id", "data_source"]]
        .drop_duplicates()["data_source"]
        .value_counts()
        .sort_index()
    )

    plt.figure(figsize=(6, 4))
    flight_counts.plot(kind="bar")
    plt.title("Number of Flights by Data Source")
    plt.xlabel("Data Source")
    plt.ylabel("Number of Flights")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_folder, "flights_by_source.png"))
    plt.close()


# Plot holdout vs CV performance
def plot_model_performance_comparison(cv_summary_df, holdout_summary_df, output_folder):
    plot_folder = ensure_plot_folder(output_folder)

    cv_df = cv_summary_df[["model", "mean_macro_f1"]].copy()
    cv_df = cv_df.rename(columns={"mean_macro_f1": "cv_macro_f1"})

    holdout_df = holdout_summary_df[["model", "macro_f1"]].copy()
    holdout_df = holdout_df.rename(columns={"macro_f1": "real_macro_f1"})

    merged = pd.merge(cv_df, holdout_df, on="model", how="inner").sort_values("cv_macro_f1", ascending=False)

    x = np.arange(len(merged))
    width = 0.35

    plt.figure(figsize=(10, 5))
    plt.bar(x - width / 2, merged["cv_macro_f1"], width=width, label="Simulator CV")
    plt.bar(x + width / 2, merged["real_macro_f1"], width=width, label="Real Holdout")
    plt.xticks(x, merged["model"], rotation=20)
    plt.ylabel("Macro F1")
    plt.title("Simulator CV vs Real Holdout Performance")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plot_folder, "sim_vs_real_model_performance.png"))
    plt.close()


# Plot histogram of latency values
def plot_latency_histogram(latency_df, title, filename, output_folder):
    if latency_df.empty:
        return

    detected = latency_df[latency_df["detected"] == True].copy()

    if detected.empty:
        return

    plot_folder = ensure_plot_folder(output_folder)

    plt.figure(figsize=(8, 5))
    plt.hist(detected["latency_sec"].dropna(), bins=20)
    plt.axvline(0, linestyle="--")
    plt.title(title)
    plt.xlabel("Latency (seconds)")
    plt.ylabel("Number of Flights")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_folder, filename))
    plt.close()


# Plot feature histograms by class
def plot_feature_histograms(dataset, output_folder):
    plot_folder = ensure_plot_folder(output_folder)

    features = ["speed_mean", "vario_mean", "turn_mean", "pitch_mean"]

    for feature in features:
        if feature not in dataset.columns:
            continue

        plt.figure(figsize=(8, 5))

        for label in sorted(dataset["label"].unique()):
            subset = dataset[dataset["label"] == label][feature].dropna()
            if len(subset) == 0:
                continue
            plt.hist(subset, bins=30, alpha=0.5, label=label)

        plt.title(f"{feature} by Class")
        plt.xlabel(feature)
        plt.ylabel("Count")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(plot_folder, f"{feature}_hist.png"))
        plt.close()


# Plot feature distributions for sim vs real
def plot_feature_source_comparison(dataset, output_folder):
    plot_folder = ensure_plot_folder(output_folder)

    features = ["speed_mean", "vario_mean", "turn_mean", "pitch_mean"]

    for feature in features:
        if feature not in dataset.columns:
            continue

        plt.figure(figsize=(8, 5))

        for source in ["sim", "real"]:
            subset = dataset[dataset["data_source"] == source][feature].dropna()
            if len(subset) == 0:
                continue
            plt.hist(subset, bins=30, alpha=0.5, label=source)

        plt.title(f"{feature}: Simulator vs Real")
        plt.xlabel(feature)
        plt.ylabel("Count")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(plot_folder, f"{feature}_sim_vs_real.png"))
        plt.close()


# PCA plot colored by class
def plot_pca_by_class(dataset, feature_cols, output_folder):
    plot_folder = ensure_plot_folder(output_folder)

    x = dataset[feature_cols].copy()
    y = dataset["label"]

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    x = imputer.fit_transform(x)
    x = scaler.fit_transform(x)

    pca = PCA(n_components=2)
    x_pca = pca.fit_transform(x)

    plt.figure(figsize=(8, 6))

    for label in sorted(y.unique()):
        mask = y == label
        plt.scatter(
            x_pca[mask, 0],
            x_pca[mask, 1],
            label=label,
            alpha=0.7
        )

    plt.title("PCA of Feature Windows by Class")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plot_folder, "pca_by_class.png"))
    plt.close()


def plot_pca_by_source(dataset, feature_cols, output_folder):
    plot_folder = ensure_plot_folder(output_folder)

    x = dataset[feature_cols].copy()
    y = dataset["data_source"]

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    x = imputer.fit_transform(x)
    x = scaler.fit_transform(x)

    pca = PCA(n_components=2)
    x_pca = pca.fit_transform(x)

    plt.figure(figsize=(8, 6))

    for source in sorted(y.unique()):
        mask = y == source
        plt.scatter(
            x_pca[mask, 0],
            x_pca[mask, 1],
            label=source,
            alpha=0.7
        )

    plt.title("PCA of Feature Windows by Data Source")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plot_folder, "pca_by_source.png"))
    plt.close()


# Compute per-class metrics directly from true/pred labels
# Compute per-class metrics directly from true/pred labels
def compute_class_metrics_df(y_true, y_pred):
     # Build label list dynamically from whatever classes are actually present
    labels = sorted(pd.Index(y_true).union(pd.Index(y_pred)).unique())
    
    precision, recall, f1_score_vals, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0
    )
    
    return pd.DataFrame({
        "label": labels,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score_vals,
        "support": support
    })

    precision, recall, f1_score_vals, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0
    )

    return pd.DataFrame({
        "label": labels,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score_vals,
        "support": support
    })


# Presentation plot: class distribution
def presentation_plot_class_distribution(dataset, output_folder):
    plot_folder = ensure_presentation_plot_folder(output_folder)

    counts = dataset["label"].value_counts().sort_values(ascending=False)

    plt.figure(figsize=(8, 5))
    plt.bar(counts.index, counts.values)
    plt.title("Class Distribution")
    plt.xlabel("Class")
    plt.ylabel("Number of Windows")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_folder, "01_class_distribution.png"))
    plt.close()


# Presentation plot: confusion matrix heatmap
def presentation_plot_confusion_matrix(confusion_df, output_folder):
    plot_folder = ensure_presentation_plot_folder(output_folder)

    labels = confusion_df.index.tolist()
    values = confusion_df.values

    plt.figure(figsize=(7, 6))
    plt.imshow(values, interpolation="nearest")
    plt.title("Confusion Matrix")
    plt.colorbar()

    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels, rotation=20)
    plt.yticks(tick_marks, labels)

    thresh = values.max() / 2.0 if values.size > 0 else 0
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            plt.text(
                j,
                i,
                str(values[i, j]),
                ha="center",
                va="center",
                color="white" if values[i, j] > thresh else "black"
            )

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_folder, "02_confusion_matrix.png"))
    plt.close()


# Presentation plot: per-class metrics
def presentation_plot_per_class_metrics(class_df, best_model_name, output_folder):
    plot_folder = ensure_presentation_plot_folder(output_folder)

    labels = class_df["label"].tolist()
    x = np.arange(len(labels))
    width = 0.25

    plt.figure(figsize=(9, 5))
    plt.bar(x - width, class_df["precision"], width=width, label="Precision")
    plt.bar(x, class_df["recall"], width=width, label="Recall")
    plt.bar(x + width, class_df["f1_score"], width=width, label="F1")

    plt.xticks(x, labels)
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title(f"Per-Class Metrics ({best_model_name})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plot_folder, "03_per_class_metrics.png"))
    plt.close()


# Presentation plot: simulator CV vs real holdout
def presentation_plot_sim_vs_real(cv_summary_df, holdout_summary_df, output_folder):
    plot_folder = ensure_presentation_plot_folder(output_folder)

    cv_df = cv_summary_df[["model", "mean_macro_f1"]].copy()
    cv_df = cv_df.rename(columns={"mean_macro_f1": "sim_cv_macro_f1"})

    holdout_df = holdout_summary_df[["model", "macro_f1"]].copy()
    holdout_df = holdout_df.rename(columns={"macro_f1": "real_holdout_macro_f1"})

    merged = pd.merge(cv_df, holdout_df, on="model", how="inner")
    merged = merged.sort_values("sim_cv_macro_f1", ascending=False)

    x = np.arange(len(merged))
    width = 0.35

    plt.figure(figsize=(10, 5))
    plt.bar(x - width / 2, merged["sim_cv_macro_f1"], width=width, label="Simulator CV")
    plt.bar(x + width / 2, merged["real_holdout_macro_f1"], width=width, label="Real Holdout")

    plt.xticks(x, merged["model"], rotation=20)
    plt.ylim(0, 1.05)
    plt.ylabel("Macro F1")
    plt.title("Simulator CV vs Real Holdout Macro-F1")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plot_folder, "04_sim_vs_real_macro_f1.png"))
    plt.close()

def plot_latency_scatter(latency_df, title, filename, output_folder):
    if latency_df.empty or "detected" not in latency_df.columns:
        return

    plot_folder = ensure_plot_folder(output_folder)

    # Separate detected and missed
    detected = latency_df[latency_df["detected"] == True].copy()
    missed = latency_df[latency_df["detected"] == False].copy()

    plt.figure(figsize=(8, 5))

    # Plot detected events
    if not detected.empty:
        detected = detected.reset_index(drop=True)
        x_det = np.arange(len(detected))
        y_det = detected["latency_sec"]

        plt.scatter(x_det, y_det, label="Detected")

    # Plot missed events (optional, at y = max or special marker)
    if not missed.empty:
        x_miss = np.arange(len(detected), len(detected) + len(missed))
        y_miss = [0] * len(missed)  # or use a fixed value like max latency

        plt.scatter(x_miss, y_miss, marker="x", label="Missed")

    plt.axhline(0, linestyle="--")

    plt.title(title)
    plt.xlabel("Event Index")
    plt.ylabel("Latency (seconds)")
    plt.legend()
    plt.tight_layout()

    plt.savefig(os.path.join(plot_folder, filename))
    plt.close()
    
# Presentation plot: latency histogram
def presentation_plot_latency_histogram(latency_df, title, filename, output_folder):
    if latency_df.empty or "detected" not in latency_df.columns:
        return

    detected = latency_df[latency_df["detected"] == True].copy()

    if detected.empty:
        return

    plot_folder = ensure_presentation_plot_folder(output_folder)

    plt.figure(figsize=(8, 5))
    plt.hist(detected["latency_sec"].dropna(), bins=4)
    plt.axvline(0, linestyle="--")
    plt.title(title)
    plt.xlabel("Latency (seconds)")
    plt.ylabel("Event Windows")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_folder, filename))
    plt.close()


# Wrapper to make presentation-ready plots
def make_presentation_plots(
    dataset,
    cv_summary_df,
    holdout_summary_df,
    confusion_df,
    latency_stall_df,
    latency_spin_df,
    y_true,
    y_pred,
    output_folder
):
    best_model_name = holdout_summary_df.sort_values("macro_f1", ascending=False).iloc[0]["model"]
    class_df = compute_class_metrics_df(y_true, y_pred)

    presentation_plot_class_distribution(dataset, output_folder)
    presentation_plot_confusion_matrix(confusion_df, output_folder)
    presentation_plot_per_class_metrics(class_df, best_model_name, output_folder)
    presentation_plot_sim_vs_real(cv_summary_df, holdout_summary_df, output_folder)

    presentation_plot_latency_histogram(
        latency_stall_df,
        "Latency Histogram: Stall Entry Detection",
        "05_latency_stall_entry.png",
        output_folder
    )

    presentation_plot_latency_histogram(
        latency_spin_df,
        "Latency Histogram: Incipient Spin Detection",
        "06_latency_incipient_spin.png",
        output_folder
    )
