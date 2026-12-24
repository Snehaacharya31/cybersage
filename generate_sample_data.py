"""Generate a synthetic network-flow dataset so the project runs without downloads.

For the real project report, also train on CIC-IDS2017 or UNSW-NB15 (see README).

Usage:
    python generate_sample_data.py --n 1500 --out data/sample_flows.csv
"""
import argparse

import numpy as np
import pandas as pd

import config

CLASSES = ["Normal", "DDoS", "BruteForce", "PortScan", "WebAttack"]


def _ip(rng, internal=False):
    if internal:
        return f"10.0.{rng.integers(0, 4)}.{rng.integers(2, 250)}"
    return f"{rng.choice([45, 91, 103, 185, 203])}.{rng.integers(0, 255)}.{rng.integers(0, 255)}.{rng.integers(1, 254)}"


def _make_class(rng, label, n):
    clip = np.clip
    if label == "Normal":
        d = dict(
            duration=rng.lognormal(0.5, 1.0, n),
            protocol_id=rng.choice([0, 1, 2], n, p=[0.75, 0.2, 0.05]),
            dst_port=rng.choice([80, 443, 53, 22, 25, 8080], n, p=[0.3, 0.4, 0.15, 0.05, 0.05, 0.05]),
            src_bytes=rng.lognormal(6.5, 1.2, n),
            dst_bytes=rng.lognormal(7.5, 1.4, n),
            packets_per_sec=rng.gamma(2.0, 6.0, n),
            syn_ratio=rng.beta(1.2, 8, n),
            failed_logins=rng.poisson(0.15, n),
            unique_dst_ports=rng.integers(1, 5, n),
            conn_count_60s=rng.poisson(8, n),
            http_error_rate=rng.beta(1.2, 25, n),
            payload_entropy=rng.normal(4.5, 0.8, n),
        )
    elif label == "DDoS":
        d = dict(
            duration=rng.exponential(0.4, n),
            protocol_id=rng.choice([0, 1, 2], n, p=[0.6, 0.25, 0.15]),
            dst_port=rng.choice([80, 443], n),
            src_bytes=rng.lognormal(4.5, 0.8, n),
            dst_bytes=rng.lognormal(2.0, 1.0, n),
            packets_per_sec=rng.uniform(600, 6000, n),
            syn_ratio=rng.beta(8, 2, n),
            failed_logins=rng.poisson(0.1, n),
            unique_dst_ports=rng.integers(1, 3, n),
            conn_count_60s=rng.integers(400, 6000, n),
            http_error_rate=rng.beta(2, 6, n),
            payload_entropy=rng.normal(3.0, 1.0, n),
        )
    elif label == "BruteForce":
        d = dict(
            duration=rng.lognormal(1.5, 0.6, n),
            protocol_id=np.zeros(n, dtype=int),
            dst_port=rng.choice([22, 21, 3389, 23], n, p=[0.55, 0.15, 0.25, 0.05]),
            src_bytes=rng.lognormal(5.0, 0.7, n),
            dst_bytes=rng.lognormal(5.2, 0.7, n),
            packets_per_sec=rng.uniform(8, 120, n),
            syn_ratio=rng.beta(3, 5, n),
            failed_logins=rng.integers(25, 900, n),
            unique_dst_ports=rng.integers(1, 3, n),
            conn_count_60s=rng.integers(25, 400, n),
            http_error_rate=rng.beta(1.2, 25, n),
            payload_entropy=rng.normal(4.0, 0.7, n),
        )
    elif label == "PortScan":
        d = dict(
            duration=rng.exponential(0.8, n),
            protocol_id=np.zeros(n, dtype=int),
            dst_port=rng.integers(1, 65535, n),
            src_bytes=rng.lognormal(3.8, 0.5, n),
            dst_bytes=rng.lognormal(2.5, 0.9, n),
            packets_per_sec=rng.uniform(40, 700, n),
            syn_ratio=rng.beta(9, 1.5, n),
            failed_logins=rng.poisson(0.1, n),
            unique_dst_ports=rng.integers(80, 1500, n),
            conn_count_60s=rng.integers(80, 1500, n),
            http_error_rate=rng.beta(1.2, 25, n),
            payload_entropy=rng.normal(2.5, 0.7, n),
        )
    else:  # WebAttack
        d = dict(
            duration=rng.lognormal(0.8, 0.7, n),
            protocol_id=np.zeros(n, dtype=int),
            dst_port=rng.choice([80, 443, 8080], n, p=[0.5, 0.35, 0.15]),
            src_bytes=rng.lognormal(8.2, 0.8, n),
            dst_bytes=rng.lognormal(7.0, 1.0, n),
            packets_per_sec=rng.uniform(10, 150, n),
            syn_ratio=rng.beta(1.5, 7, n),
            failed_logins=rng.poisson(0.3, n),
            unique_dst_ports=rng.integers(1, 3, n),
            conn_count_60s=rng.integers(10, 150, n),
            http_error_rate=rng.beta(5, 3, n),
            payload_entropy=rng.normal(6.2, 0.7, n),
        )
    df = pd.DataFrame(d)
    df["failed_logins"] = df["failed_logins"].astype(int)
    df["payload_entropy"] = clip(df["payload_entropy"], 0, 8)
    return df


def generate(n_per_class=300, seed=42, noise=0.03):
    """Return a DataFrame of synthetic flows with a small amount of label noise."""
    rng = np.random.default_rng(seed)
    frames = []
    for label in CLASSES:
        n = n_per_class * 2 if label == "Normal" else n_per_class
        part = _make_class(rng, label, n)
        part[config.LABEL_COL] = label
        frames.append(part)
    df = pd.concat(frames, ignore_index=True)

    # Label noise: a few flows look like another class (makes metrics realistic)
    flip = rng.random(len(df)) < noise
    df.loc[flip, config.LABEL_COL] = rng.choice(CLASSES, flip.sum())

    df.insert(0, "timestamp", pd.date_range("2026-12-01", periods=len(df), freq="7s").astype(str))
    df.insert(1, "src_ip", [_ip(rng) for _ in range(len(df))])
    df.insert(2, "dst_ip", [_ip(rng, internal=True) for _ in range(len(df))])
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300, help="flows per attack class (Normal gets 2x)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(config.SAMPLE_CSV))
    args = ap.parse_args()

    df = generate(args.n, args.seed)
    config.DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Saved {len(df)} flows to {args.out}")
    print(df[config.LABEL_COL].value_counts())


if __name__ == "__main__":
    main()
