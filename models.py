import os
import json
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# Return ML feature columns only
def get_feature_columns(df):
    exclude = {
        "label",
        "start_time",
        "end_time",
        "start_time_sec",
        "end_time_sec",
        "flight_id",
        "data_source",
    }
    return [c for c in df.columns if c not in exclude]


# Build baseline models
def build_models():
    return {
        "logistic_regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))
        ]),
        "rbf_svm": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", class_weight="balanced"))
        ]),
        "random_forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=300,
                random_state=42,
                class_weight="balanced"
            ))
        ]),
        "gradient_boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", GradientBoostingClassifier(random_state=42))
        ]),
        "knn": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=7))
        ])
    }


# Split by source: sim for training, real for testing
def split_sim_vs_real(df):
    train_df = df[df["data_source"] == "sim"].copy()
    test_df = df[df["data_source"] == "real"].copy()

    if train_df.empty:
        raise ValueError("No simulator data found. Training set is empty.")
    if test_df.empty:
        raise ValueError("No real flight data found. Test set is empty.")

    return train_df, test_df


# Run grouped CV on simulator training set only
def cross_validate_models(train_df, n_splits=5):
    feature_cols = get_feature_columns(train_df)

    x = train_df[feature_cols]
    y = train_df["label"]
    groups = train_df["flight_id"]

    unique_flights = train_df["flight_id"].nunique()
    actual_splits = min(n_splits, unique_flights)

    if actual_splits < 2:
        raise ValueError("Need at least 2 unique simulator flights for grouped cross-validation.")

    group_kfold = GroupKFold(n_splits=actual_splits)
    models = build_models()

    cv_results = {}

    for model_name, model in models.items():
        fold_rows = []

        for fold_num, (train_idx, val_idx) in enumerate(group_kfold.split(x, y, groups), start=1):
            x_train = x.iloc[train_idx]
            y_train = y.iloc[train_idx]
            x_val = x.iloc[val_idx]
            y_val = y.iloc[val_idx]

            fold_model = clone(model)
            fold_model.fit(x_train, y_train)
            y_pred = fold_model.predict(x_val)

            fold_rows.append({
                "model": model_name,
                "fold": fold_num,
                "accuracy": accuracy_score(y_val, y_pred),
                "macro_f1": f1_score(y_val, y_pred, average="macro"),
                "weighted_f1": f1_score(y_val, y_pred, average="weighted"),
                "n_train_windows": len(train_idx),
                "n_val_windows": len(val_idx),
                "n_train_flights": train_df.iloc[train_idx]["flight_id"].nunique(),
                "n_val_flights": train_df.iloc[val_idx]["flight_id"].nunique(),
            })

        fold_df = pd.DataFrame(fold_rows)

        cv_results[model_name] = {
            "fold_df": fold_df,
            "mean_accuracy": fold_df["accuracy"].mean(),
            "mean_macro_f1": fold_df["macro_f1"].mean(),
            "std_macro_f1": fold_df["macro_f1"].std(),
        }

    return cv_results


# Train on sim, evaluate on real
def train_and_evaluate_holdout(train_df, test_df):
    feature_cols = get_feature_columns(train_df)

    x_train = train_df[feature_cols]
    y_train = train_df["label"]

    x_test = test_df[feature_cols]
    y_test = test_df["label"]

    models = build_models()
    holdout_results = {}
    fitted_models = {}

    for model_name, model in models.items():
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)

        holdout_results[model_name] = {
            "accuracy": accuracy_score(y_test, y_pred),
            "macro_f1": f1_score(y_test, y_pred, average="macro"),
            "weighted_f1": f1_score(y_test, y_pred, average="weighted"),
            "report": classification_report(y_test, y_pred, digits=3),
            "predictions": y_pred,
        }

        fitted_models[model_name] = model

    best_name = max(holdout_results, key=lambda k: holdout_results[k]["macro_f1"])
    best_model = fitted_models[best_name]

    return holdout_results, fitted_models, best_name, best_model


# Save CV results
def save_cv_results(cv_results, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    summary_rows = []
    fold_frames = []

    for model_name, info in cv_results.items():
        summary_rows.append({
            "model": model_name,
            "mean_accuracy": info["mean_accuracy"],
            "mean_macro_f1": info["mean_macro_f1"],
            "std_macro_f1": info["std_macro_f1"],
        })
        fold_frames.append(info["fold_df"])

    summary_df = pd.DataFrame(summary_rows).sort_values("mean_macro_f1", ascending=False)
    folds_df = pd.concat(fold_frames, ignore_index=True)

    summary_df.to_csv(os.path.join(output_folder, "cv_summary.csv"), index=False)
    folds_df.to_csv(os.path.join(output_folder, "cv_folds.csv"), index=False)

    with open(os.path.join(output_folder, "cv_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary_rows, f, indent=2)

    return summary_df, folds_df


# Save holdout results
def save_holdout_results(holdout_results, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    rows = []

    with open(os.path.join(output_folder, "holdout_reports.txt"), "w", encoding="utf-8") as f:
        for model_name, info in holdout_results.items():
            rows.append({
                "model": model_name,
                "accuracy": info["accuracy"],
                "macro_f1": info["macro_f1"],
                "weighted_f1": info["weighted_f1"],
            })

            f.write(f"{model_name}\n")
            f.write("=" * 60 + "\n")
            f.write(f"Accuracy: {info['accuracy']:.4f}\n")
            f.write(f"Macro F1: {info['macro_f1']:.4f}\n")
            f.write(f"Weighted F1: {info['weighted_f1']:.4f}\n")
            f.write(info["report"] + "\n\n")

    summary_df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    summary_df.to_csv(os.path.join(output_folder, "holdout_summary.csv"), index=False)

    return summary_df
