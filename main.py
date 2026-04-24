import os
import pandas as pd

from csv_loader import load_all_csv_flights
from signals import compute_all_signals
from features import extract_all_features
from labels import assign_labels
from models import (
    split_sim_vs_real,
    cross_validate_models,
    train_and_evaluate_holdout,
    save_cv_results,
    save_holdout_results,
    get_feature_columns,
)
from evaluation import (
    save_confusion_matrix,
    save_latency_outputs,
)
from plots import (
    plot_label_counts,
    plot_label_counts_by_source,
    plot_windows_per_flight,
    plot_flights_by_source,
    plot_model_performance_comparison,
    plot_latency_histogram,
    plot_feature_histograms,
    plot_feature_source_comparison,
    plot_pca_by_class,
    plot_pca_by_source,
    make_presentation_plots,
    plot_latency_scatter,
)


# Save basic dataset outputs
def save_dataset_outputs(dataset, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    dataset.to_csv(os.path.join(output_folder, "combined_dataset.csv"), index=False)

    dataset["label"].value_counts().rename_axis("label").reset_index(name="count").to_csv(
        os.path.join(output_folder, "label_counts.csv"),
        index=False
    )

    dataset["flight_id"].value_counts().rename_axis("flight_id").reset_index(name="num_windows").to_csv(
        os.path.join(output_folder, "windows_per_flight.csv"),
        index=False
    )

    dataset[["flight_id", "data_source"]].drop_duplicates().to_csv(
        os.path.join(output_folder, "flight_sources.csv"),
        index=False
    )


def main():
    data_folder = "data_csv"
    output_folder = "outputs"
    os.makedirs(output_folder, exist_ok=True)

    # Step 1: load all parsed CSV flights
    all_raw = load_all_csv_flights(data_folder)

    print("\nFlights found:", all_raw["flight_id"].nunique())
    print(all_raw[["flight_id", "data_source"]].drop_duplicates()["data_source"].value_counts())

    # Step 2: compute signals
    all_signals = compute_all_signals(all_raw)

    # Step 3: extract sliding-window features
    all_features = extract_all_features(
        all_signals,
        window_sec=2.0,
        step_sec=0.5,
        fs=10
    )

    # Step 4: assign labels
    dataset = assign_labels(all_features)

    print("\nDataset columns:")
    print(dataset.columns.tolist())

    print("\nLabel counts:")
    print(dataset["label"].value_counts())

    print("\nLabel counts by source:")
    print(dataset.groupby(["data_source", "label"]).size())

    save_dataset_outputs(dataset, output_folder)

    # Step 5: split sim vs real
    train_df, test_df = split_sim_vs_real(dataset)

    pd.DataFrame({"flight_id": sorted(train_df["flight_id"].unique())}).to_csv(
        os.path.join(output_folder, "train_flights.csv"),
        index=False
    )

    pd.DataFrame({"flight_id": sorted(test_df["flight_id"].unique())}).to_csv(
        os.path.join(output_folder, "test_flights.csv"),
        index=False
    )

    print("\nSimulator train flights:", train_df["flight_id"].nunique())
    print("Real test flights:", test_df["flight_id"].nunique())
    print("Simulator train windows:", len(train_df))
    print("Real test windows:", len(test_df))

    # Step 6: grouped CV on simulator only
    cv_results = cross_validate_models(train_df, n_splits=5)
    cv_summary_df, cv_folds_df = save_cv_results(cv_results, output_folder)

    print("\nGrouped CV summary:")
    print(cv_summary_df)

    # Step 7: train on sim, test on real
    holdout_results, fitted_models, best_name, best_model = train_and_evaluate_holdout(train_df, test_df)
    holdout_summary_df = save_holdout_results(holdout_results, output_folder)

    print("\nReal holdout summary:")
    print(holdout_summary_df)

    print("\nBest model:", best_name)

    # Save best-model predictions for reference
    y_true = test_df["label"].reset_index(drop=True)
    y_pred = pd.Series(holdout_results[best_name]["predictions"], name="pred_label")

    best_preds_df = pd.DataFrame({
        "true_label": y_true,
        "pred_label": y_pred
    })

    best_preds_df.to_csv(
        os.path.join(output_folder, "best_model_predictions.csv"),
        index=False
    )

    # Step 8: confusion matrix and EVENT-BASED latency on real data
    feature_cols = get_feature_columns(test_df)

    save_confusion_matrix(
        best_model,
        best_name,
        holdout_results,
        test_df,
        feature_cols,
        output_folder
    )

    latency_stall, latency_spin, latency_summary = save_latency_outputs(
      best_name,
      holdout_results,
      test_df,
      output_folder,
      max_detection_delay=10.0
  )

    print("\nLatency summary:")
    print(latency_summary)

    # Step 9: general analysis plots
    plot_label_counts(dataset, output_folder)
    plot_label_counts_by_source(dataset, output_folder)
    plot_windows_per_flight(dataset, output_folder)
    plot_flights_by_source(dataset, output_folder)
    plot_feature_histograms(dataset, output_folder)
    plot_feature_source_comparison(dataset, output_folder)
    plot_model_performance_comparison(cv_summary_df, holdout_summary_df, output_folder)
    plot_pca_by_class(dataset, get_feature_columns(dataset), output_folder)
    plot_pca_by_source(dataset, get_feature_columns(dataset), output_folder)

    plot_latency_histogram(
        latency_stall,
        "Latency Histogram: Stall Entry Detection on Real Flights",
        "latency_stall_entry.png",
        output_folder
    )

    plot_latency_scatter(
        latency_stall,
        "Latency Scatter: Stall Entry Detection",
        "latency_stall_scatter.png",
        output_folder
    )
    
    plot_latency_scatter(
        latency_spin,
        "Latency Scatter: Incipient Spin Detection",
        "latency_spin_scatter.png",
        output_folder
    )
    plot_latency_histogram(
        latency_spin,
        "Latency Histogram: Incipient Spin Detection on Real Flights",
        "latency_incipient_spin.png",
        output_folder
    )

    # Step 10: presentation-ready plots
    confusion_df = pd.read_csv(
        os.path.join(output_folder, "best_model_confusion_matrix.csv"),
        index_col=0
    )

    make_presentation_plots(
        dataset=dataset,
        cv_summary_df=cv_summary_df,
        holdout_summary_df=holdout_summary_df,
        confusion_df=confusion_df,
        latency_stall_df=latency_stall,
        latency_spin_df=latency_spin,
        y_true=y_true,
        y_pred=y_pred,
        output_folder=output_folder
    )

    print("\nSaved outputs:")
    print("outputs/combined_dataset.csv")
    print("outputs/flight_sources.csv")
    print("outputs/label_counts.csv")
    print("outputs/windows_per_flight.csv")
    print("outputs/train_flights.csv")
    print("outputs/test_flights.csv")
    print("outputs/cv_summary.csv")
    print("outputs/cv_folds.csv")
    print("outputs/cv_summary.json")
    print("outputs/holdout_summary.csv")
    print("outputs/holdout_reports.txt")
    print("outputs/best_model_predictions.csv")
    print("outputs/best_model_confusion_matrix.csv")
    print("outputs/latency_stall_entry.csv")
    print("outputs/latency_incipient_spin.csv")
    print("outputs/latency_summary.csv")
    print("outputs/plots/")
    print("outputs/presentation_plots/")


if __name__ == "__main__":
    main()
