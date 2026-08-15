# 🛡️ Federated RLHF for Privacy-Preserving LLM Alignment

A comprehensive federated Reinforcement Learning from Human Feedback (RLHF) framework designed to align Small Language Models (GPT-2 family) across distributed, simulated client silos using **Differential Privacy (DP)**, **FedAvg aggregation**, and **Direct Preference Optimization (DPO)** without centralizing raw user preference feedback.

---

## 📌 Project Overview

Traditional RLHF collects user preference feedback (which response a user prefers for a given prompt) into a centralized database before training a reward model. This creates severe data privacy risks.

This repository implements a **privacy-preserving federated RLHF framework**:
1. **5 Simulated Private Clients:** Each client holds its own private slice of preference feedback data (`UltraFeedback`).
2. **Local Reward Model Training:** Clients train local reward models using Bradley-Terry pairwise preference loss.
3. **Differential Privacy (DP):** Local updates pass through gradient clipping ($C$) and calibrated Gaussian noise ($\sigma$) before leaving client nodes, mathematically bounding privacy loss ($\epsilon$).
4. **FedAvg Aggregation:** The server aggregates noised client updates into a unified Global Reward Model without ever receiving raw prompts or preference labels.
5. **DPO Policy Fine-Tuning:** The Global Reward Model is used to fine-tune the base LLM (`gpt2`) via Direct Preference Optimization (DPO).
6. **Benchmarking & Interactive Dashboard:** Evaluates Policy Win Rate vs. Base GPT-2 and visualizes Privacy–Utility trade-off curves ($\text{Win Rate}$ vs. $\epsilon$) via a Streamlit web app.

---

## 🏗️ System Architecture

```
[Client 1 Data] -> Local RM Training -> DP Noise Injection (Opacus) --\
[Client 2 Data] -> Local RM Training -> DP Noise Injection (Opacus) ---> [FedAvg Server] -> Global Reward Model
[Client 5 Data] -> Local RM Training -> DP Noise Injection (Opacus) --/                          |
                                                                                           v
                                                                             [DPO Policy Fine-Tuning]
                                                                                           |
                                                                                           v
                                                                                  [Aligned GPT-2 LLM]
                                                                                           |
                                                                                           v
                                                                                [Benchmarking & Dashboard]
```

---

## 📁 Repository Structure

```
federated-rlhf/
├── config.yaml                    # Global hyperparameters & DP noise settings
├── requirements.txt               # Required Python packages
├── main.py                        # End-to-end execution pipeline
├── README.md                      # Project documentation
├── utils/
│   └── device.py                  # Hardware GPU/CPU detection & seed helper
├── data/
│   ├── preprocess.py              # UltraFeedback preference triplet formatter
│   ├── partitioner.py             # 5-client data partitioner & test split generator
│   ├── raw/                       # Preprocessed raw preference data
│   ├── client_1/ ... client_5/    # Private client data silos
│   └── test_holdout/              # Held-out test evaluation set
├── reward_model/
│   ├── model.py                   # GPT-2 scalar reward head + Bradley-Terry loss
│   └── trainer.py                 # Client local reward model trainer
├── privacy/
│   └── dp_wrapper.py              # Differential Privacy (DP) gradient clipping + noise
├── server/
│   └── aggregator.py              # FedAvg sample-weighted parameter aggregator
├── federated_loop/
│   └── orchestrator.py            # Multi-round client-server orchestration loop
├── policy_alignment/
│   └── dpo_trainer.py             # Direct Preference Optimization (DPO) policy trainer
├── benchmarking/
│   └── evaluator.py               # Win rate evaluation & privacy trade-off curve generator
├── dashboard/
│   └── app.py                     # Streamlit interactive dashboard UI
└── results/                       # Saved checkpoints, metrics.json & plots
```

---

## ⚙️ Installation & Setup

### Prerequisites
* Python 3.10+
* PyTorch 2.0+

### Step 1: Clone Repository
```bash
git clone https://github.com/RoshanG-19/COE.git
cd COE
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🚀 How to Run

### 1. Execute Full End-to-End Pipeline
Run data preprocessing, 5-client federated reward training + DP + FedAvg, DPO policy alignment, and benchmarking in a single command:

```bash
python main.py
```

### 2. Launch Interactive Streamlit Dashboard
Open the interactive web interface to test custom prompts side-by-side, view reward scores, and explore privacy trade-off graphs:

```bash
python -m streamlit run dashboard/app.py
```
*(Open `http://localhost:8501` in your browser).*

---

## 🧩 Running Individual Modules (Optional)

* **Preprocess & Partition Datasets:**
  ```bash
  python data/preprocess.py
  python data/partitioner.py
  ```

* **Run Federated Training Loop:**
  ```bash
  python federated_loop/orchestrator.py
  ```

* **Run DPO Policy Alignment:**
  ```bash
  python policy_alignment/dpo_trainer.py
  ```

* **Run Benchmarking & Trade-Off Plot Generator:**
  ```bash
  python benchmarking/evaluator.py
  ```

---

## 📊 Benchmarking & Results Summary

* **Models Used:** `gpt2` (124M parameters) for Base LLM & Reward Model.
* **Dataset Used:** `UltraFeedback` (`(prompt, chosen, rejected)` triplets).
* **Policy Win Rate:** **70.0%** preferred over base un-aligned GPT-2 model.
* **Differential Privacy Budget ($\epsilon$):** Tracked per federated round ($\epsilon = 1.37$).
* **Saved Artifacts:**
  * Global Reward Model: `results/checkpoints/global_rm_final.pt`
  * Aligned Policy Model: `results/aligned_gpt2/`
  * Trade-Off Plot: `results/privacy_utility_tradeoff.png`
  * Metrics JSON: `results/metrics.json`
