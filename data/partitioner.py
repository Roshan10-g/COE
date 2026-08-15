import os
import json
import random
import yaml

def partition_data(config_path="config.yaml"):
    """Partition preprocessed dataset into N clients and a held-out test split."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    seed = config["system"]["seed"]
    random.seed(seed)

    raw_file = os.path.join("data", "raw", "preprocessed_ultrafeedback.json")
    if not os.path.exists(raw_file):
        raise FileNotFoundError(f"Raw data file {raw_file} not found. Run preprocess.py first.")

    with open(raw_file, "r", encoding="utf-8") as f:
        samples = json.load(f)

    random.shuffle(samples)

    num_clients = config["data"]["num_clients"]
    test_ratio = config["data"]["test_split_ratio"]
    max_test_samples = config["data"].get("max_test_samples", 200)
    max_client_samples = config["data"].get("max_samples_per_client", 500)

    # 1. Separate test holdout
    num_test = min(int(len(samples) * test_ratio), max_test_samples)
    test_samples = samples[:num_test]
    train_pool = samples[num_test:]

    test_dir = os.path.join("data", "test_holdout")
    os.makedirs(test_dir, exist_ok=True)
    with open(os.path.join(test_dir, "test.json"), "w", encoding="utf-8") as f:
        json.dump(test_samples, f, indent=2)
    print(f"Saved {len(test_samples)} test samples to {os.path.join(test_dir, 'test.json')}")

    # 2. Partition across N clients (IID)
    client_data_size = len(train_pool) // num_clients
    partition_stats = {}

    for client_id in range(1, num_clients + 1):
        start_idx = (client_id - 1) * client_data_size
        end_idx = start_idx + client_data_size
        c_samples = train_pool[start_idx:end_idx]

        if max_client_samples and len(c_samples) > max_client_samples:
            c_samples = c_samples[:max_client_samples]

        client_dir = os.path.join("data", f"client_{client_id}")
        os.makedirs(client_dir, exist_ok=True)
        client_file = os.path.join(client_dir, "train.json")

        with open(client_file, "w", encoding="utf-8") as f:
            json.dump(c_samples, f, indent=2)

        partition_stats[f"client_{client_id}"] = len(c_samples)
        print(f"Client {client_id}: {len(c_samples)} samples saved to {client_file}")

    print("\nData Partitioning Summary:")
    print(f"Total Raw: {len(samples)} | Test Holdout: {len(test_samples)}")
    for k, v in partition_stats.items():
        print(f"  {k}: {v} samples")

if __name__ == "__main__":
    partition_data()
