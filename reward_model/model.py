import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

def build_reward_model(model_name: str = "gpt2"):
    """Build GPT-2 sequence classification model with scalar reward head."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=1
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    return model, tokenizer

def compute_pairwise_loss(chosen_rewards, rejected_rewards):
    """Compute Bradley-Terry pairwise preference loss: -log(sigmoid(r_chosen - r_rejected))."""
    logits_diff = chosen_rewards - rejected_rewards
    loss = -torch.nn.functional.logsigmoid(logits_diff).mean()
    return loss
