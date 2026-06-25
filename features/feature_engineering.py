"""
features/feature_engineering.py

Converts packet-level records (output of preprocessing/pcap_to_flows.py)
into one feature row per flow. These are the classic "time-related
features" used throughout the encrypted-traffic-classification literature
(packet size stats + inter-arrival-time stats + duration), since payload
content is unavailable under TLS/VPN encryption.
"""

import os
import numpy as np
import pandas as pd


def compute_flow_features(packet_df: pd.DataFrame) -> pd.DataFrame:
    """
    Input: packet-level DataFrame with columns
        flow_id, label, timestamp, packet_size, protocol
    Output: one row per flow_id with aggregated statistical features.
    """
    feature_rows = []

    for flow_id, group in packet_df.groupby("flow_id"):
        group = group.sort_values("timestamp")

        sizes = group["packet_size"].values
        timestamps = group["timestamp"].values
        label = group["label"].iloc[0]
        protocol = group["protocol"].iloc[0]

        if len(timestamps) < 2:
            # Need at least 2 packets to compute inter-arrival times
            continue

        inter_arrival = np.diff(timestamps)
        duration = timestamps[-1] - timestamps[0]
        if duration <= 0:
            continue

        feature_rows.append({
            "flow_id": flow_id,
            "label": label,
            "protocol": protocol,
            "packet_count": len(sizes),
            "duration": duration,
            "mean_pkt_size": np.mean(sizes),
            "std_pkt_size": np.std(sizes),
            "min_pkt_size": np.min(sizes),
            "max_pkt_size": np.max(sizes),
            "mean_iat": np.mean(inter_arrival),
            "std_iat": np.std(inter_arrival),
            "min_iat": np.min(inter_arrival),
            "max_iat": np.max(inter_arrival),
            "bytes_per_sec": np.sum(sizes) / duration,
            "packets_per_sec": len(sizes) / duration,
            # earliest packet timestamp -- used later to build T0..T3 time buckets
            "first_seen": timestamps[0],
        })

    return pd.DataFrame(feature_rows)


if __name__ == "__main__":
    INPUT_PATH = os.path.join("data", "processed", "packet_records.csv")
    OUTPUT_PATH = os.path.join("data", "processed", "flows_features.csv")

    packet_df = pd.read_csv(INPUT_PATH)
    flow_features = compute_flow_features(packet_df)

    flow_features.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {len(flow_features)} flow feature rows to {OUTPUT_PATH}")
    print(flow_features["label"].value_counts())
