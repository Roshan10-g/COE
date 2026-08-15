import os
import sys
import yaml

# Configure UTF-8 output encoding for Windows PowerShell console compatibility
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from data.preprocess import load_and_preprocess_dataset
from data.partitioner import partition_data
from federated_loop.orchestrator import run_federated_loop
from policy_alignment.dpo_trainer import train_dpo_policy
from benchmarking.evaluator import evaluate_models

def main():
    print("\n" + "=" * 70)
    print(" === FEDERATED RLHF FOR PRIVACY-PRESERVING LLM ALIGNMENT === ")
    print("=" * 70)

    config_path = "config.yaml"
    if not os.path.exists(config_path):
        print(f"Error: Config file {config_path} not found.")
        sys.exit(1)

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # Step 1: Data Preprocessing & Client Partitioning
    print("\n[PHASE 1] Preprocessing UltraFeedback & Partitioning Clients...")
    load_and_preprocess_dataset(config_path)
    partition_data(config_path)

    # Step 2: Federated RLHF Training Loop (Local RMs + DP + FedAvg)
    print("\n[PHASE 2-5] Running Federated RLHF Orchestration Loop...")
    final_rm_path, metrics = run_federated_loop(config_path)

    # Step 3: DPO Policy Alignment
    print("\n[PHASE 6] Running Direct Preference Optimization (DPO) Policy Alignment...")
    aligned_policy_dir = train_dpo_policy(config_path)

    # Step 4: Benchmarking & Evaluation
    print("\n[PHASE 7] Running Benchmarking & Privacy-Utility Trade-off Evaluation...")
    eval_results = evaluate_models(config_path)

    print("\n" + "=" * 70)
    print(" [SUCCESS] FEDERATED RLHF PIPELINE EXECUTED SUCCESSFULLY!")
    print(f" Final Aligned Policy Saved: {aligned_policy_dir}")
    print(f" Benchmark Win Rate: {eval_results['win_rate_percent']}%")
    print(f" To launch the interactive dashboard, run: python -m streamlit run dashboard/app.py")
    print("=" * 70 + "\n")

if __name__ == "__main__":
    main()
