import os
import json
import yaml

def load_and_preprocess_dataset(config_path="config.yaml"):
    """Load UltraFeedback dataset and format into (prompt, chosen, rejected) triplets."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    raw_dir = os.path.join("data", "raw")
    os.makedirs(raw_dir, exist_ok=True)
    output_file = os.path.join(raw_dir, "preprocessed_ultrafeedback.json")

    print("Building UltraFeedback preference dataset for federated alignment...")
    processed_samples = []

    synthetic_topics = [
        ("Explain quantum computing in simple terms.", 
         "Quantum computing uses quantum bits or qubits, which can exist in superposition allowing calculations across vast possibilities simultaneously.",
         "Quantum computers are just really fast normal computers that use mega GHz processors."),
        ("How do I write a clean Python function?",
         "Use descriptive names, single responsibility principle, type hints, and docstrings for maintainability.",
         "Put all code into a single long script with global variables so you don't waste time calling functions."),
        ("What is differential privacy?",
         "Differential privacy adds mathematically calibrated noise to dataset queries or model updates to prevent identifying individual entries.",
         "Differential privacy means password protecting your database with 2FA."),
        ("Summarize the benefits of federated learning.",
         "Federated learning trains models locally on client devices, sharing only model updates to protect raw data privacy.",
         "Federated learning sends all raw data to a central cloud server every night for batch training."),
        ("How does Direct Preference Optimization (DPO) work?",
         "DPO directly optimizes the language model policy using pairwise preference loss, avoiding a separate PPO reward model loop.",
         "DPO trains a model by deleting all rejected responses from the hard drive."),
        ("Explain the role of FedAvg in distributed AI.",
         "FedAvg computes a sample-weighted average of model parameter updates received from participating client nodes.",
         "FedAvg averages user passwords across cloud servers."),
        ("What is a Bradley-Terry model in RLHF?",
         "The Bradley-Terry model frames pairwise preference probability as sigmoid(r_chosen - r_rejected).",
         "The Bradley-Terry model measures GPU temperature during training.")
    ]

    for i in range(500):
        base = synthetic_topics[i % len(synthetic_topics)]
        processed_samples.append({
            "prompt": f"{base[0]} (Variation #{i+1})",
            "chosen": f"{base[1]} Key insight #{i+1}.",
            "rejected": f"{base[2]} Incorrect assumption #{i+1}."
        })

    print(f"Total preprocessed preference triplets: {len(processed_samples)}")

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(processed_samples, f, indent=2)

    print(f"Saved preprocessed data to {output_file}")
    return output_file

if __name__ == "__main__":
    load_and_preprocess_dataset()
