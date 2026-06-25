"""
preprocessing/pcap_to_flows.py

Reads .pcap files (organized as data/raw_pcaps/<label>/*.pcap) and extracts
per-packet records grouped by flow (5-tuple). Requires tshark installed
and on PATH (comes with Wireshark on Windows).

Output: a list of dicts, one per packet, with flow-id + timing + size info.
This is intentionally "dumb" (no aggregation yet) -- aggregation into
per-flow feature vectors happens in features/feature_engineering.py
"""

import os
import glob
import pyshark
import pandas as pd
from tqdm import tqdm


def get_flow_key(pkt):
    """
    Build a 5-tuple flow key. Falls back gracefully if a layer is missing
    (e.g. non-IP packets, which we skip).
    """
    try:
        proto = pkt.transport_layer  # 'TCP' or 'UDP' or None
        if proto is None:
            return None
        ip_layer = pkt.ip if hasattr(pkt, "ip") else pkt.ipv6
        src_ip = ip_layer.src
        dst_ip = ip_layer.dst
        src_port = pkt[proto].srcport
        dst_port = pkt[proto].dstport

        # Normalize direction so A->B and B->A packets land in the same flow
        if (src_ip, src_port) <= (dst_ip, dst_port):
            key = (src_ip, src_port, dst_ip, dst_port, proto)
        else:
            key = (dst_ip, dst_port, src_ip, src_port, proto)
        return key
    except AttributeError:
        return None


def parse_pcap(pcap_path, label, max_packets=None):
    """
    Parses a single pcap file using tshark via pyshark.
    Returns a list of packet-level dict records.
    """
    records = []
    cap = pyshark.FileCapture(pcap_path, keep_packets=False, use_json=True)

    count = 0
    for pkt in cap:
        if max_packets is not None and count >= max_packets:
            break
        flow_key = get_flow_key(pkt)
        if flow_key is None:
            continue

        try:
            size = int(pkt.length)
            ts = float(pkt.sniff_timestamp)
        except (AttributeError, ValueError):
            continue

        records.append({
            "flow_id": "_".join(flow_key),
            "label": label,
            "timestamp": ts,
            "packet_size": size,
            "src_ip": flow_key[0],
            "dst_ip": flow_key[2],
            "protocol": flow_key[4],
        })
        count += 1

    cap.close()
    return records


def parse_all_pcaps(raw_pcap_root, max_packets_per_file=None):
    """
    Walks data/raw_pcaps/<label>/*.pcap, parses every file, and returns
    one combined DataFrame of packet-level records across all classes.
    """
    all_records = []
    label_dirs = [d for d in glob.glob(os.path.join(raw_pcap_root, "*")) if os.path.isdir(d)]

    if not label_dirs:
        raise FileNotFoundError(
            f"No label subfolders found under {raw_pcap_root}. "
            f"Expected structure: data/raw_pcaps/<label>/*.pcap"
        )

    for label_dir in label_dirs:
        label = os.path.basename(label_dir)
        pcap_files = glob.glob(os.path.join(label_dir, "*.pcap")) + \
                     glob.glob(os.path.join(label_dir, "*.pcapng"))

        for pcap_file in tqdm(pcap_files, desc=f"Parsing [{label}]"):
            try:
                records = parse_pcap(pcap_file, label, max_packets=max_packets_per_file)
                all_records.extend(records)
            except Exception as e:
                print(f"  [WARN] Failed to parse {pcap_file}: {e}")

    df = pd.DataFrame(all_records)
    return df


if __name__ == "__main__":
    RAW_PCAP_ROOT = os.path.join("data", "raw_pcaps")
    OUTPUT_PATH = os.path.join("data", "processed", "packet_records.csv")

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    df = parse_all_pcaps(RAW_PCAP_ROOT, max_packets_per_file=20000)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {len(df)} packet records to {OUTPUT_PATH}")
