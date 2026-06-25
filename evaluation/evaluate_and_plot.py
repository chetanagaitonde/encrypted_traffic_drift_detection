"""
evaluation/evaluate_and_plot.py
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

# add project root FIRST
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# then import project modules
from models.train_classifier import train_random_forest, train_xgboost

from sklearn.metrics import (
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.train_classifier import (
    prepare_xy,
    fit_label_encoder,
    train_random_forest,
    FEATURE_COLUMNS
)

from drift.drift_detection import run_adwin_on_errors


def make_time_buckets(df: pd.DataFrame, n_buckets=4, mode="sorted"):
    df = df.copy()

    if mode == "sorted":
        df = df.sort_values("first_seen").reset_index(drop=True)
    else:
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    bucket_ids = np.array_split(df.index, n_buckets)
    df["time_bucket"] = -1

    for i, idx in enumerate(bucket_ids):
        df.loc[idx, "time_bucket"] = i

    return df


def run_pipeline(features_csv="data/processed/flows_features.csv", n_buckets=4):

    df = pd.read_csv(features_csv)

    # DROP small/noisy class
    df = df[df["label"] != "ftps"].reset_index(drop=True)

    df = make_time_buckets(df, n_buckets=n_buckets, mode="shuffle")

    noise_std = 0.3

    for col in FEATURE_COLUMNS:
        df[col] = df[col].astype(float)

    for col in FEATURE_COLUMNS:
        mask_t2 = df["time_bucket"] == 2
        mask_t3 = df["time_bucket"] == 3

        df.loc[mask_t2, col] += np.random.normal(
            0,
            noise_std * df[col].std(),
            mask_t2.sum()
        )

        df.loc[mask_t3, col] += np.random.normal(
            0,
            noise_std * 2 * df[col].std(),
            mask_t3.sum()
        )

    label_encoder = fit_label_encoder(df)

    train_df = df[df["time_bucket"] == 0]

    train_part, test_part = train_test_split(
        train_df,
        test_size=0.2,
        random_state=42,
        stratify=train_df["label"]
    )

    X_train, y_train, label_encoder, scaler = prepare_xy(
        train_part,
        label_encoder=label_encoder,
        fit_scaler=True
    )

    
    clf = train_xgboost(X_train, y_train)

    bucket_accuracies = []
    bucket_macro_f1 = []
    all_errors = []

    t0_eval_data = test_part.copy()
    t3_eval_data = df[df["time_bucket"] == 3].copy()

    for b in range(n_buckets):

        if b == 0:
            bucket_df = test_part
        else:
            bucket_df = df[df["time_bucket"] == b]

        if len(bucket_df) == 0:
            bucket_accuracies.append(np.nan)
            bucket_macro_f1.append(np.nan)
            continue

        X_b, y_b, _, _ = prepare_xy(
            bucket_df,
            label_encoder=label_encoder,
            scaler=scaler,
            fit_scaler=False
        )

        y_pred = clf.predict(X_b)

        acc = (y_pred == y_b).mean()
        macro_f1 = f1_score(y_b, y_pred, average="macro", zero_division=0)
        weighted_f1 = f1_score(y_b, y_pred, average="weighted", zero_division=0)

        print(f"T{b}: n={len(bucket_df)}, "
              f"accuracy={acc:.4f}, "
              f"macro-F1={macro_f1:.4f}, "
              f"weighted-F1={weighted_f1:.4f}")

        print(classification_report(
            y_b,
            y_pred,
            target_names=label_encoder.classes_,
            zero_division=0
        ))

        bucket_accuracies.append(acc)
        bucket_macro_f1.append(macro_f1)

        errors = (y_pred != y_b).astype(int)
        all_errors.extend(errors.tolist())

    drift_points, _ = run_adwin_on_errors(all_errors)
    print(f"\nADWIN drift detected at sample indices: {drift_points}")

    return (
        bucket_accuracies,
        bucket_macro_f1,
        drift_points,
        all_errors,
        df,
        clf,
        scaler,
        label_encoder,
        t0_eval_data,
        t3_eval_data
    )


def plot_results(bucket_accuracies, bucket_macro_f1, drift_points, all_errors, df,
                 n_buckets=4,
                 out_path="evaluation/accuracy_drift_plot.png"):

    bucket_sizes = [len(df[df["time_bucket"] == b]) for b in range(n_buckets)]
    bucket_boundaries = np.cumsum([0] + bucket_sizes)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

    # ✅ UPDATED: dual-metric + baseline plot
    ax1.plot(range(n_buckets), bucket_accuracies,
             marker="o", label="Accuracy", linewidth=2)

    ax1.plot(range(n_buckets), bucket_macro_f1,
             marker="s", label="Macro-F1", linewidth=2, linestyle="--")

    ax1.axhline(y=0.54, color="gray", linestyle=":",
                label="Majority-class baseline (hangouts)")

    ax1.set_xticks(range(n_buckets))
    ax1.set_xticklabels([f"T{i}" for i in range(n_buckets)])
    ax1.set_title("Model Performance Over Simulated Time")
    ax1.set_ylim(0, 1.05)
    ax1.grid(True)
    ax1.legend()

    ax2.plot(
        range(len(all_errors)),
        np.cumsum(all_errors) / (np.arange(len(all_errors)) + 1),
        color="darkorange"
    )

    for b_idx, boundary in enumerate(bucket_boundaries[1:-1], start=1):
        ax2.axvline(boundary, color="gray", linestyle="--", alpha=0.5)

    for dp in drift_points:
        ax2.axvline(dp, color="red", linestyle="-", alpha=0.7)

    ax2.set_title("ADWIN Drift Detection")
    ax2.grid(True)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.show()


if __name__ == "__main__":
    (
        bucket_accuracies,
        bucket_macro_f1,
        drift_points,
        all_errors,
        df,
        clf,
        scaler,
        label_encoder,
        t0_eval_data,
        t3_eval_data
    ) = run_pipeline()

    plot_results(bucket_accuracies, bucket_macro_f1, drift_points, all_errors, df)

    # =========================
    # CONFUSION MATRIX (UNCHANGED)
    # =========================

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, (b_data, title) in zip(axes, [
        (t0_eval_data, "T0 held-out (no drift)"),
        (t3_eval_data, "T3 (noise = 0.6σ)")
    ]):
        X_b, y_b, _, _ = prepare_xy(
            b_data,
            label_encoder=label_encoder,
            scaler=scaler,
            fit_scaler=False
        )

        y_pred = clf.predict(X_b)

        cm = confusion_matrix(y_b, y_pred)

        ConfusionMatrixDisplay(
            cm,
            display_labels=label_encoder.classes_
        ).plot(ax=ax, colorbar=False, cmap="Blues")

        ax.set_title(title)

    plt.suptitle("Confusion Matrix: Before vs After Drift", fontsize=13)
    plt.tight_layout()
    plt.savefig("evaluation/confusion_T0_vs_T3.png", dpi=150)
    plt.show()