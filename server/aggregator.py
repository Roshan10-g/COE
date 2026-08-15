import copy
import torch

def aggregate_updates(client_updates: list) -> dict:
    """
    Perform Federated Averaging (FedAvg) over participating client updates.
    
    Args:
        client_updates: List of dicts, each containing:
                        - 'client_id': int
                        - 'state_dict': PyTorch state_dict tensor dictionary
                        - 'num_samples': int (for sample-weighted averaging)
                        
    Returns:
        aggregated_global_state_dict: Unified global model weights
    """
    if not client_updates:
        raise ValueError("Cannot aggregate empty list of client updates.")

    total_samples = sum(u["num_samples"] for u in client_updates)
    print(f"\n[Server] Aggregating updates from {len(client_updates)} clients (Total samples: {total_samples})...")

    # Deepcopy first client's state dict structure to hold zero tensors
    aggregated_state_dict = copy.deepcopy(client_updates[0]["state_dict"])
    
    for key in aggregated_state_dict.keys():
        # Initialize zero tensor matching key shape and dtype
        aggregated_state_dict[key] = torch.zeros_like(aggregated_state_dict[key], dtype=torch.float32)

    # Perform sample-weighted aggregation: Sum_i (n_i / N) * W_i
    for update in client_updates:
        weight = update["num_samples"] / total_samples
        client_dict = update["state_dict"]
        
        for key in aggregated_state_dict.keys():
            aggregated_state_dict[key] += client_dict[key].to(torch.float32) * weight

    print("[Server] FedAvg Aggregation successfully completed.")
    return aggregated_state_dict
