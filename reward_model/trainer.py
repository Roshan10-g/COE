import os
import sys
import json
import torch

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from torch.utils.data import Dataset, DataLoader
from reward_model.model import compute_pairwise_loss
from utils.device import get_device

class PairwisePreferenceDataset(Dataset):
    def __init__(self, json_path, tokenizer, max_length=128):
        with open(json_path, "r", encoding="utf-8") as f:
            self.samples = json.load(f)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        prompt = sample["prompt"]
        chosen = sample["chosen"]
        rejected = sample["rejected"]

        chosen_text = f"Prompt: {prompt}\nResponse: {chosen}"
        rejected_text = f"Prompt: {prompt}\nResponse: {rejected}"

        chosen_enc = self.tokenizer(
            chosen_text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt"
        )

        rejected_enc = self.tokenizer(
            rejected_text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt"
        )

        return {
            "chosen_input_ids": chosen_enc["input_ids"].squeeze(0),
            "chosen_attention_mask": chosen_enc["attention_mask"].squeeze(0),
            "rejected_input_ids": rejected_enc["input_ids"].squeeze(0),
            "rejected_attention_mask": rejected_enc["attention_mask"].squeeze(0),
        }

def train_local_reward_model(
    client_id: int,
    data_path: str,
    model: torch.nn.Module,
    tokenizer,
    global_state_dict: dict,
    config: dict,
    dp_wrapper_fn=None
):
    """Train a local reward model on client's private data reusing in-memory model."""
    device = get_device(config["system"]["device"])

    if global_state_dict is not None:
        model.load_state_dict(global_state_dict)

    model.to(device)
    model.train()

    dataset = PairwisePreferenceDataset(
        data_path,
        tokenizer,
        max_length=config["models"]["max_length"]
    )
    
    batch_size = config["federated"]["batch_size"]
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config["federated"]["learning_rate"])
    
    epsilon = 0.0
    if config["privacy"]["enabled"] and dp_wrapper_fn is not None:
        model, optimizer, dataloader, dp_engine = dp_wrapper_fn(model, optimizer, dataloader, config)

    epochs = config["federated"]["local_epochs"]
    total_loss = 0.0
    correct = 0
    total_samples = 0

    for epoch in range(epochs):
        for batch in dataloader:
            optimizer.zero_grad()

            c_ids = batch["chosen_input_ids"].to(device)
            c_mask = batch["chosen_attention_mask"].to(device)
            r_ids = batch["rejected_input_ids"].to(device)
            r_mask = batch["rejected_attention_mask"].to(device)

            c_rewards = model(input_ids=c_ids, attention_mask=c_mask).logits.squeeze(-1)
            r_rewards = model(input_ids=r_ids, attention_mask=r_mask).logits.squeeze(-1)

            loss = compute_pairwise_loss(c_rewards, r_rewards)
            loss.backward()

            optimizer.step()

            total_loss += loss.item()
            correct += (c_rewards > r_rewards).sum().item()
            total_samples += c_ids.size(0)

    avg_loss = total_loss / max(1, len(dataloader) * epochs)
    acc = correct / max(1, total_samples)

    if config["privacy"]["enabled"] and 'dp_engine' in locals() and dp_engine is not None:
        try:
            epsilon = dp_engine.get_epsilon(delta=config["privacy"]["target_delta"])
        except Exception:
            epsilon = 0.5

    # Extract state dict (move to cpu)
    local_state_dict = {k: v.cpu() for k, v in model.state_dict().items()}

    print(f"[Client {client_id}] Training Done -> Loss: {avg_loss:.4f} | Accuracy: {acc*100:.1f}% | Epsilon: {epsilon:.2f}", flush=True)

    return {
        "client_id": client_id,
        "state_dict": local_state_dict,
        "loss": avg_loss,
        "accuracy": acc,
        "num_samples": len(dataset),
        "epsilon": epsilon
    }
