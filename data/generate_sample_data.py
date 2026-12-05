"""
Generate a sample network traffic dataset for testing ANOMALYNET
This creates a small CSV with realistic network traffic features
"""
import pandas as pd
import numpy as np

def generate_sample_dataset(n_samples=5000, anomaly_ratio=0.05):
    """
    Generate synthetic network traffic data

    Args:
        n_samples: Total number of records
        anomaly_ratio: Proportion of anomalies (default 5%)
    """
    np.random.seed(42)

    n_anomalies = int(n_samples * anomaly_ratio)
    n_normal = n_samples - n_anomalies

    # Generate normal traffic
    normal_data = {
        'dur': np.random.exponential(0.5, n_normal),  # Duration in seconds
        'spkts': np.random.poisson(50, n_normal),  # Source packets
        'dpkts': np.random.poisson(50, n_normal),  # Destination packets
        'sbytes': np.random.normal(5000, 1000, n_normal),  # Source bytes
        'dbytes': np.random.normal(5000, 1000, n_normal),  # Destination bytes
        'rate': np.random.normal(100, 20, n_normal),  # Packet rate
        'sttl': np.random.randint(50, 65, n_normal),  # Source TTL
        'dttl': np.random.randint(50, 65, n_normal),  # Dest TTL
        'sload': np.random.normal(500, 100, n_normal),  # Source load
        'dload': np.random.normal(500, 100, n_normal),  # Dest load
        'proto': np.random.choice(['tcp', 'udp', 'icmp'], n_normal, p=[0.7, 0.25, 0.05]),
        'service': np.random.choice(['-', 'http', 'dns', 'ssh', 'ftp'], n_normal, p=[0.3, 0.4, 0.15, 0.1, 0.05]),
        'label': 0  # Normal
    }

    # Generate anomalous traffic (more extreme values)
    anomaly_data = {
        'dur': np.random.exponential(2, n_anomalies),  # Longer duration
        'spkts': np.random.poisson(500, n_anomalies),  # Many more packets
        'dpkts': np.random.poisson(10, n_anomalies),  # Asymmetric
        'sbytes': np.random.normal(50000, 10000, n_anomalies),  # Much larger
        'dbytes': np.random.normal(500, 100, n_anomalies),  # Small response
        'rate': np.random.normal(1000, 200, n_anomalies),  # High rate
        'sttl': np.random.randint(1, 30, n_anomalies),  # Unusual TTL
        'dttl': np.random.randint(1, 30, n_anomalies),
        'sload': np.random.normal(5000, 1000, n_anomalies),  # High load
        'dload': np.random.normal(50, 10, n_anomalies),
        'proto': np.random.choice(['tcp', 'udp', 'icmp'], n_anomalies, p=[0.5, 0.4, 0.1]),
        'service': np.random.choice(['-', 'http', 'dns', 'ssh', 'ftp'], n_anomalies, p=[0.5, 0.2, 0.15, 0.1, 0.05]),
        'label': 1  # Attack
    }

    # Combine and shuffle
    df_normal = pd.DataFrame(normal_data)
    df_anomaly = pd.DataFrame(anomaly_data)
    df = pd.concat([df_normal, df_anomaly], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Add ID column
    df.insert(0, 'id', range(1, len(df) + 1))

    return df

if __name__ == "__main__":
    print("Generating sample network traffic dataset...")
    df = generate_sample_dataset(n_samples=5000, anomaly_ratio=0.05)

    # Save to CSV
    output_path = "sample_network_traffic.csv"
    df.to_csv(output_path, index=False)

    print(f"✓ Generated {len(df)} records ({df['label'].sum()} anomalies)")
    print(f"✓ Saved to: {output_path}")
    print(f"\nDataset preview:")
    print(df.head())
    print(f"\nLabel distribution:")
    print(df['label'].value_counts())
