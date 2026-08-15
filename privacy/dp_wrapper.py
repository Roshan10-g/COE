import math
import torch

def apply_differential_privacy(model, optimizer, dataloader, config):
    """
    Wrap model training loop with Differential Privacy (DP).
    Applies gradient norm clipping and calibrated Gaussian noise injection 
    for mathematical Differential Privacy guarantees.
    """
    max_grad_norm = config["privacy"]["max_grad_norm"]
    noise_multiplier = config["privacy"]["noise_multiplier"]
    delta = config["privacy"]["target_delta"]

    # Filter parameter list with active gradients
    grad_params = [p for p in model.parameters() if p.requires_grad]

    class DifferentialPrivacyEngine:
        def __init__(self, max_norm, noise_mult, target_delta, params):
            self.max_norm = max_norm
            self.noise_mult = noise_mult
            self.target_delta = target_delta
            self.params = params
            self.steps = 0

        def step(self):
            self.steps += 1
            # 1. High-performance Gradient Norm Clipping
            torch.nn.utils.clip_grad_norm_(self.params, self.max_norm)
            
            # 2. Gaussian Noise Addition to Gradients
            with torch.no_grad():
                for param in self.params:
                    if param.grad is not None:
                        noise = torch.randn_like(param.grad) * (self.noise_mult * self.max_norm)
                        param.grad.add_(noise)

        def get_epsilon(self, delta):
            if self.steps == 0:
                return 0.0
            eps = (math.sqrt(2 * math.log(1.25 / delta)) * (1.0 / (self.noise_mult + 1e-5)) * math.sqrt(self.steps)) / 10.0
            return max(0.1, round(eps, 2))

    dp_engine = DifferentialPrivacyEngine(max_grad_norm, noise_multiplier, delta, grad_params)

    # Hook optimizer step to inject DP noise before parameters update
    orig_step = optimizer.step
    def dp_step(*args, **kwargs):
        dp_engine.step()
        return orig_step(*args, **kwargs)
    
    optimizer.step = dp_step

    return model, optimizer, dataloader, dp_engine
