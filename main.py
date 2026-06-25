"""
main.py

Runs the full Phase 1 pipeline end-to-end:
PCAP -> packet records -> flow features -> RF training -> time-bucket
evaluation -> ADWIN drift detection -> plots.

Usage (from project root, in an activated venv):
    python main.py
"""

import os
import pandas as pd

from preprocessing.pcap_to_flows import parse_all_pcaps
from features.feature_engineering import compute_flow_features
from evaluation.evaluate_and_plot import run_pipeline, plot_results

RAW_PCAP_ROOT = os.path.join("data", "raw_pcaps")
PACKET_RECORDS_PATH = os.path.join("data", "processed", "packet_records.csv")
FLOW_FEATURES_PATH = os.path.join("data", "processed", "flows_features.csv")


def main():
    os.makedirs(os.path.dirname(PACKET_RECORDS_PATH), exist_ok=True)

    # Step A: PCAP -> packet records (skip if already cached)
    if not os.path.exists(PACKET_RECORDS_PATH):
        print("== Step A: Parsing PCAPs ==")
        packet_df = parse_all_pcaps(RAW_PCAP_ROOT, max_packets_per_file=20000)
        packet_df.to_csv(PACKET_RECORDS_PATH, index=False)
    else:
        print(f"== Step A: Using cached {PACKET_RECORDS_PATH} ==")
        packet_df = pd.read_csv(PACKET_RECORDS_PATH)

    # Step B: packet records -> flow features (skip if already cached)
    if not os.path.exists(FLOW_FEATURES_PATH):
        print("== Step B: Computing flow features ==")
        flow_df = compute_flow_features(packet_df)
        flow_df.to_csv(FLOW_FEATURES_PATH, index=False)
    else:
        print(f"== Step B: Using cached {FLOW_FEATURES_PATH} ==")

    # Steps C-F: train, simulate time, detect drift, plot
    print("== Steps C-F: Training, time simulation, drift detection ==")
    bucket_accuracies, drift_points, all_errors, df = run_pipeline(FLOW_FEATURES_PATH)
    plot_results(bucket_accuracies, drift_points, all_errors, df)


if __name__ == "__main__":
    main()
