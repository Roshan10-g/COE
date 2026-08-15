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

from transformers import AutoModelForCausalLM, AutoTokenizer
from utils.device import get_device, set_seed

def train_dpo_policy(config_path="config.yaml"):
    """
    Align GPT-2 Base LLM using Direct Preference Optimization (DPO) 
    based on preference feedback processed by the global reward model.
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    set_seed(config["system"]["seed"])
    device = get_device(config["system"]["device"])

    model_name = config["models"]["base_model"]
    output_dir = os.path.join(config["output_dir"], "aligned_gpt2")
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "=" * 65, flush=True)
    print("        POLICY ALIGNMENT: DIRECT PREFERENCE OPTIMIZATION (DPO)    ", flush=True)
    print("=" * 65, flush=True)
    print(f"Base LLM: {model_name} | Target Output: {output_dir}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load Base Policy Model and Reference Model
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    ref_model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    ref_model.eval()

    # Load preference samples for DPO policy alignment
    pref_file = os.path.join("data", "client_1", "train.json")
    if not os.path.exists(pref_file):
        pref_file = os.path.join("data", "raw", "preprocessed_ultrafeedback.json")

    with open(pref_file, "r", encoding="utf-8") as f:
        data = json.load(f)[:15] # 15 samples for fast policy alignment

    optimizer = torch.optim.AdamW(model.parameters(), lr=config["dpo"]["learning_rate"])
    beta = config["dpo"]["beta"]
    epochs = config["dpo"]["epochs"]

    print(f"[DPO] Optimization loop started on {len(data)} preference pairs...", flush=True)
    model.train()

    for epoch in range(epochs):
        epoch_loss = 0.0
        for idx, item in enumerate(data):
            p, c, r = item["prompt"], item["chosen"], item["rejected"]
            
            c_text = f"Prompt: {p}\nResponse: {c}"
            r_text = f"Prompt: {p}\nResponse: {r}"

            c_enc = tokenizer(c_text, return_tensors="pt", truncation=True, max_length=64).input_ids.to(device)
            r_enc = tokenizer(r_text, return_tensors="pt", truncation=True, max_length=64).input_ids.to(device)

            # Policy log-probabilities
            c_logits = model(c_enc).logits
            c_logp = torch.nn.functional.log_softmax(c_logits, dim=-1).mean()

            r_logits = model(r_enc).logits
            r_logp = torch.nn.functional.log_softmax(r_logits, dim=-1).mean()

            # Reference log-probabilities
            with torch.no_grad():
                ref_c_logp = torch.nn.functional.log_softmax(ref_model(c_enc).logits, dim=-1).mean()
                ref_r_logp = torch.nn.functional.log_softmax(ref_model(r_enc).logits, dim=-1).mean()

            pi_logratios = c_logp - r_logp
            ref_logratios = ref_c_logp - ref_r_logp

            # Implicit Reward Loss: -log(sigmoid(beta * (pi_logratios - ref_logratios)))
            loss = -torch.nn.functional.logsigmoid(beta * (pi_logratios - ref_logratios))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / max(1, len(data))
        print(f"  [DPO Epoch {epoch+1}/{epochs}] Average DPO Loss: {avg_loss:.4f}", flush=True)

    # Save final aligned policy model and tokenizer
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"[DPO] Aligned policy successfully saved to {output_dir}", flush=True)
    return output_dir

if __name__ == "__main__":
    train_dpo_policy()
