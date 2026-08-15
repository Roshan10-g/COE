import os
import sys
import json
import yaml
import torch

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from reward_model.model import build_reward_model, compute_pairwise_loss
from reward_model.trainer import train_local_reward_model, PairwisePreferenceDataset
from privacy.dp_wrapper import apply_differential_privacy
from server.aggregator import aggregate_updates
from torch.utils.data import DataLoader
from utils.device import get_device, set_seed

def evaluate_global_model(model, tokenizer, test_file, config):
    """Evaluate global reward model accuracy and loss on held-out test split."""
    if not os.path.exists(test_file):
        return 0.0, 0.0

    device = get_device(config["system"]["device"])
    dataset = PairwisePreferenceDataset(test_file, tokenizer, max_length=config["models"]["max_length"])
    dataloader = DataLoader(dataset, batch_size=config["federated"]["batch_size"], shuffle=False)

    model.eval()
    model.to(device)

    total_loss = 0.0
    correct = 0
    total_samples = 0

    with torch.no_grad():
        for batch in dataloader:
            c_ids = batch["chosen_input_ids"].to(device)
            c_mask = batch["chosen_attention_mask"].to(device)
            r_ids = batch["rejected_input_ids"].to(device)
            r_mask = batch["rejected_attention_mask"].to(device)

            c_rewards = model(input_ids=c_ids, attention_mask=c_mask).logits.squeeze(-1)
            r_rewards = model(input_ids=r_ids, attention_mask=r_mask).logits.squeeze(-1)

            loss = compute_pairwise_loss(c_rewards, r_rewards)
            total_loss += loss.item()

            correct += (c_rewards > r_rewards).sum().item()
            total_samples += c_ids.size(0)

    avg_loss = total_loss / max(1, len(dataloader))
    acc = correct / max(1, total_samples)
    return avg_loss, acc

def run_federated_loop(config_path="config.yaml"):
    """Execute main Federated RLHF training loop across simulated clients."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    set_seed(config["system"]["seed"])

    output_dir = config["output_dir"]
    checkpoint_dir = os.path.join(output_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    print("=" * 65)
    print("      FEDERATED RLHF TRAINING LOOP (PRIVACY-PRESERVING)      ")
    print("=" * 65)
    print(f"Num Clients: {config['data']['num_clients']} | DP Enabled: {config['privacy']['enabled']}")
    print(f"Federated Rounds: {config['federated']['num_rounds']} | Local Epochs: {config['federated']['local_epochs']}")
    print("-" * 65)

    # Initialize Base Reward Model once in-memory
    model_name = config["models"]["reward_model"]
    global_model, tokenizer = build_reward_model(model_name)
    global_state_dict = {k: v.cpu() for k, v in global_model.state_dict().items()}

    num_clients = config["data"]["num_clients"]
    num_rounds = config["federated"]["num_rounds"]
    test_file = os.path.join("data", "test_holdout", "test.json")

    metrics_history = []

    for round_num in range(1, num_rounds + 1):
        print(f"\n--- [ROUND {round_num} / {num_rounds}] ---", flush=True)
        client_updates = []
        round_epsilons = []

        # Local training for each simulated client
        for client_id in range(1, num_clients + 1):
            client_data_path = os.path.join("data", f"client_{client_id}", "train.json")
            if not os.path.exists(client_data_path):
                print(f"Warning: Client {client_id} data path not found. Skipping.", flush=True)
                continue

            update = train_local_reward_model(
                client_id=client_id,
                data_path=client_data_path,
                model=global_model,
                tokenizer=tokenizer,
                global_state_dict=global_state_dict,
                config=config,
                dp_wrapper_fn=apply_differential_privacy if config["privacy"]["enabled"] else None
            )

            client_updates.append(update)
            round_epsilons.append(update["epsilon"])

        # Aggregate client updates via FedAvg
        global_state_dict = aggregate_updates(client_updates)

        # Load aggregated weights into global model for evaluation
        global_model.load_state_dict(global_state_dict)
        test_loss, test_acc = evaluate_global_model(global_model, tokenizer, test_file, config)

        max_eps = max(round_epsilons) if round_epsilons else 0.0
        avg_client_loss = sum(u["loss"] for u in client_updates) / max(1, len(client_updates))

        print(f"\n>>> Round {round_num} Global Evaluation -> Test Accuracy: {test_acc*100:.2f}% | Test Loss: {test_loss:.4f} | Max Epsilon: {max_eps:.2f}", flush=True)

        round_metric = {
            "round": round_num,
            "test_loss": test_loss,
            "test_accuracy": test_acc,
            "avg_client_loss": avg_client_loss,
            "max_epsilon": max_eps
        }
        metrics_history.append(round_metric)

        # Save checkpoint
        ckpt_path = os.path.join(checkpoint_dir, f"global_rm_round_{round_num}.pt")
        torch.save(global_state_dict, ckpt_path)

    # Save final model
    final_path = os.path.join(checkpoint_dir, "global_rm_final.pt")
    torch.save(global_state_dict, final_path)
    
    # Save training log
    log_file = os.path.join(output_dir, "federated_log.json")
    with open(log_file, "w") as f:
        json.dump(metrics_history, f, indent=2)

    print(f"\nFederated training completed! Final model saved to {final_path}")
    return final_path, metrics_history

if __name__ == "__main__":
    run_federated_loop()
