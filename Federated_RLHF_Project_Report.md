# Federated RLHF for Privacy-Preserving LLM Alignment
### Build Specification Report

**Problem Statement (C7):** Design a federated RLHF framework enabling distributed alignment of LLMs without centralized storage of user feedback data.

**Purpose of this document:** This is a complete, phase-wise build specification. It is written to be detailed enough that an AI coding assistant (in an IDE) can implement each phase directly from the instructions below, with correct models, libraries, and file structure.

---

## 1. Project Overview

Traditional RLHF collects everyone's preference feedback (which response they liked better) into one central server before training a reward model. This project instead simulates multiple independent "clients," each holding its own private slice of preference data. Each client trains locally, applies differential privacy noise to its model updates, and only those noised updates are sent to a central server. The server aggregates updates across clients (FedAvg) into a single global reward model, which is then used to align a small language model via Direct Preference Optimization (DPO). The system is benchmarked against a centralized (non-federated, non-private) baseline to measure the alignment-vs-privacy trade-off.

---

## 2. Deliverables Mapping

| Deliverable | What it corresponds to in this build |
|---|---|
| Federated alignment architecture | Phases 0–2, 5 (client/server simulation loop) |
| Privacy-preserving reward aggregation framework | Phase 3–4 (DP noise + FedAvg) |
| Distributed preference optimization engine | Phase 2, 6 (local reward models + DPO fine-tuning) |
| Federated alignment benchmarking platform | Phase 7 (evaluation + dashboard) |

---

## 3. System Architecture (high level)

```
[Client 1: private data] --\
[Client 2: private data] ---> local reward model training --> DP noise applied --> updates sent
[Client N: private data] --/                                                             |
                                                                                            v
                                                                            [Central server: FedAvg aggregation]
                                                                                            |
                                                                                            v
                                                                            [Global reward model]
                                                                                            |
                                                                                            v
                                                                     [DPO fine-tuning of base LLM = "aligned policy"]
                                                                                            |
                                                                                            v
                                                              [Updated model redistributed to clients for next round]
```

This loop repeats for a fixed number of federated rounds (start with 3–5 rounds; more if time and compute allow).

---

## 4. Models to Use

| Component | Model | Why this choice |
|---|---|---|
| Base LLM to be aligned | **GPT-2 small (124M)** or **DistilGPT2** (Hugging Face) | Small enough to fine-tune on a free-tier GPU (Colab / Kaggle) in reasonable time; well-documented; supported out of the box by Hugging Face `transformers` and `trl` |
| Reward model | GPT-2 small with a **classification head** (`AutoModelForSequenceClassification` or a custom scalar-output head on top of GPT-2) | Reuses the same tokenizer/architecture family as the base LLM, keeps the project consistent and easier to debug |
| Alternative (if GPU/time is very limited) | **DistilBERT** as a standalone reward model, decoupled from the base LLM | Smaller and faster to train if the reward model is the bottleneck; still valid, since the reward model doesn't have to share architecture with the policy model |

Do not attempt LLaMA, Mistral, or any 1B+ parameter model — they will not fine-tune in reasonable time without paid compute, and the extra scale adds no value to what this project needs to demonstrate.

---

## 5. Datasets to Use

| Dataset | Role in this project | Notes |
|---|---|---|
| **UltraFeedback** (Hugging Face: `openbmb/UltraFeedback`) | Primary dataset — use this for reward model training and DPO fine-tuning | Already structured as prompt + multiple ranked responses; easiest to convert into "chosen vs rejected" pairs, which is exactly what DPO needs |
| **OpenAssistant Dataset (OASST1/2)** | Secondary dataset — use for the centralized baseline comparison, or as a second client-partitioning source to show the system generalizes across datasets | Conversational, human-annotated; good for demonstrating cross-dataset robustness if time permits |
| **Stack Exchange Preferences Dataset** | Optional / stretch — use only if you want a domain-specific alignment demo (e.g., technical Q&A alignment) | More niche; only add this if Phases 0–7 are done comfortably ahead of deadline |

**Recommendation:** Build the entire pipeline around UltraFeedback first. Only bring in OpenAssistant once the pipeline works end-to-end — trying to support multiple dataset formats from day one will slow you down.

---

## 6. Phase-by-Phase Build Plan

### Phase 0 — Environment Setup
**Goal:** Get a working, reproducible environment before writing any pipeline code.

- Platform: Google Colab (free GPU tier) or Kaggle Notebooks — both give free T4 GPUs, sufficient for GPT-2 small.
- Libraries to install: `transformers`, `datasets`, `trl` (Hugging Face's RLHF/DPO library), `opacus` (differential privacy), `torch`, `accelerate`, `evaluate`, `matplotlib`, `pandas`, `streamlit` (only needed later, for Phase 7 dashboard).
- Verify GPU is detected before proceeding to any training phase.
- Deliverable of this phase: a clean notebook/environment where `import torch, transformers, trl, opacus` all succeed and a GPU is visible.

### Phase 1 — Data Preparation & Client Partitioning
**Goal:** Turn UltraFeedback into simulated "private" data silos.

- Load UltraFeedback from Hugging Face `datasets`.
- Convert each entry into a `(prompt, chosen_response, rejected_response)` triplet — this is the standard format DPO expects.
- Decide the number of simulated clients (recommended: **5 clients** — enough to demonstrate federation without excessive runtime).
- Partition the dataset across clients. Two strategies to consider and describe in your report:
  - **IID partitioning** — randomly shuffle and split evenly across clients (simplest, use this first).
  - **Non-IID partitioning** — split by topic/category so each client's data distribution differs (more realistic, and a strong addition to your report's "real-world justification" section — mention as future work if time-limited).
- Keep a small held-out test split (10–15% of the full dataset) that no client sees — this is used later for benchmarking.
- Deliverable: 5 separate data subsets (simulating 5 clients) + 1 shared held-out test set.

### Phase 2 — Local Reward Model Training (per client)
**Goal:** Each simulated client trains its own reward model on its own private data only.

- Architecture: GPT-2 small with a sequence classification head, or a lightweight Bradley-Terry style reward head (a single linear layer producing a scalar score per response).
- Training objective: standard pairwise preference loss — the model should score the "chosen" response higher than the "rejected" response for the same prompt.
- Each client trains independently, starting from the same initial reward model weights each federated round (this is required for FedAvg to work correctly — averaging only makes sense if all clients started from the same point).
- Keep local training short (1–2 epochs per round) — the point is many federated rounds of light training, not one long local training run.
- Deliverable: a `train_local_reward_model(client_data, base_weights)` capability that any client can invoke independently, producing an updated local weight set.

### Phase 3 — Privacy-Preserving Update Mechanism
**Goal:** Before any client's update leaves its local training, protect it from leaking information about the underlying private data.

- Use **Opacus** to wrap the local reward model training loop with differential privacy: gradients are clipped to a maximum norm, then calibrated Gaussian noise is added.
- Key hyperparameters to tune and report: **noise multiplier**, **gradient clipping norm**, and **target epsilon (ε)** — the standard measure of privacy loss (lower ε = stronger privacy, but usually costs some model accuracy).
- Log the epsilon value achieved after every client's local training round — this is a required number for your benchmarking report later.
- Deliverable: every client update that reaches the server has passed through DP noising, with the epsilon value recorded per round.

### Phase 4 — Federated Aggregation (Server Side)
**Goal:** Combine noised client updates into a single global reward model, without the server ever seeing raw data.

- Implement **FedAvg**: the server receives each client's noised weight update and computes a simple (or weighted-by-dataset-size) average across all clients.
- The server never receives — and the code should never pass — any raw prompts, responses, or preference labels. Only weight tensors.
- After aggregation, the new global reward model becomes the starting point that all clients re-download for the next federated round.
- Deliverable: an `aggregate_updates(list_of_client_updates) -> global_model_weights` function description, plus a log of how the reward model's evaluation accuracy changes round over round.

### Phase 5 — Federated Training Loop (Orchestration)
**Goal:** Tie Phases 1–4 together into repeated rounds.

- For each round (recommend 3–5 rounds total):
  1. Server distributes current global reward model to all clients.
  2. Each client trains locally on its own data (Phase 2).
  3. Each client applies DP noise to its update (Phase 3).
  4. Server aggregates all client updates (Phase 4).
  5. Log round number, average client loss, and current epsilon.
- Deliverable: a full round-by-round training log (a simple CSV or printed table is fine) showing the reward model improving over rounds while epsilon accumulates.

### Phase 6 — Distributed Preference Optimization (Policy Alignment)
**Goal:** Use the final global reward model to actually align the base LLM.

- Use Hugging Face's `trl` library's **DPO Trainer** — this takes `(prompt, chosen, rejected)` triplets directly and fine-tunes the base LLM (GPT-2 small) without needing a separate PPO reinforcement learning loop, which is significantly simpler to implement correctly.
- Two implementation options, pick one based on time available:
  - **Simplified/recommended:** run DPO once, centrally, using the *combined preference signal* implied by the final global reward model (i.e., use the reward model to re-rank/re-label a large preference set, then DPO-train on that).
  - **Fully distributed (stretch goal):** run a lightweight DPO update locally on each client using its own reward model, then federate those policy updates the same way as Phase 4. Only attempt this if Phases 0–7 (below) are already complete with time to spare, since it doubles the complexity of the aggregation logic.
- Deliverable: one fine-tuned "aligned" GPT-2 model, saved and loadable for evaluation.

### Phase 7 — Benchmarking & Evaluation
**Goal:** Prove the system works and quantify the privacy/performance trade-off.

- Evaluate three models on the held-out test split from Phase 1:
  1. **Base model** — GPT-2 small, no alignment at all.
  2. **Federated + DP aligned model** — the output of Phase 6.
  3. **Centralized baseline** — same data pooled together (no federation, no DP), trained the traditional RLHF/DPO way. This is your "upper bound" comparison to show the cost of privacy.
- Metrics to compute and report:
  - **Reward model accuracy**: percentage of test pairs where the reward model correctly ranks the chosen response above the rejected one.
  - **Win rate**: how often the aligned model's generated response is preferred (by the reward model, or by a small manual human evaluation of ~20-30 sample prompts) compared to the base model's response.
  - **Privacy–utility trade-off curve**: re-run Phase 3 with 3-4 different epsilon targets (e.g., strict privacy vs relaxed privacy) and plot win-rate against epsilon. This single chart is the strongest, most "research-grade" result you can produce for this project.
- Deliverable: a results table + at least one trade-off plot (matplotlib is sufficient).

### Phase 8 — Reporting & Dashboard (Optional Polish)
**Goal:** Present results clearly for submission/demo.

- Build a simple **Streamlit** dashboard (a single `app.py`) that lets a viewer: pick a prompt, see the base model's response vs the aligned model's response side by side, and view the benchmarking charts from Phase 7.
- This is optional relative to the four core deliverables but significantly strengthens a live demo/viva presentation.

---

## 7. Suggested Repository Structure

```
federated-rlhf/
├── data/
│   ├── raw/                     (downloaded UltraFeedback)
│   ├── client_1/ ... client_5/  (partitioned private subsets)
│   └── test_holdout/
├── reward_model/                (Phase 2 code + saved checkpoints per round)
├── privacy/                     (Phase 3 — Opacus DP wrapper)
├── server/                      (Phase 4 — FedAvg aggregation logic)
├── federated_loop/              (Phase 5 — round orchestration + logs)
├── policy_alignment/            (Phase 6 — DPO training)
├── benchmarking/                (Phase 7 — evaluation scripts + plots)
├── dashboard/                   (Phase 8 — Streamlit app, optional)
├── results/                     (CSV logs, epsilon tracking, plots)
└── report/                      (final written report, architecture diagrams)
```

---

## 8. Feasibility & Risk Notes

- **Compute:** everything above is sized to run on a free-tier Colab/Kaggle GPU. If training feels too slow, reduce: number of federated rounds, local epochs per round, or dataset size per client (a few thousand examples per client is plenty to demonstrate the concept).
- **"Federated" here means simulated, not truly distributed across machines.** This is standard practice for academic FL prototypes and does not weaken the deliverable — the architecture and privacy mechanics are what's being evaluated, not real network infrastructure.
- **Biggest complexity risk:** trying to do fully distributed DPO (Phase 6's stretch goal) too early. Get the simplified centralized-DPO-on-federated-reward-model version working first; only attempt full distribution if time remains.
- **Biggest "wow factor" for evaluation:** the privacy–utility trade-off plot in Phase 7. Prioritize getting that working over any UI polish.

---

## 9. Suggested Timeline (assuming a ~6-week project window)

| Week | Focus |
|---|---|
| 1 | Phase 0 + Phase 1 (environment, dataset, client partitioning) |
| 2 | Phase 2 (local reward model training, single client working end-to-end) |
| 3 | Phase 3 + Phase 4 (DP noise + FedAvg aggregation) |
| 4 | Phase 5 (full federated loop across all clients, multiple rounds) |
| 5 | Phase 6 (DPO alignment of base LLM using global reward model) |
| 6 | Phase 7 + Phase 8 (benchmarking, trade-off plots, optional dashboard, final report writing) |

---

## 10. Summary of Key Libraries

| Library | Used for |
|---|---|
| `transformers` (Hugging Face) | Base LLM (GPT-2/DistilGPT2), tokenization, reward model head |
| `datasets` (Hugging Face) | Loading and processing UltraFeedback / OpenAssistant |
| `trl` (Hugging Face) | DPO Trainer for policy alignment |
| `opacus` (Meta) | Differential privacy — gradient clipping + noise injection |
| `torch` | Underlying deep learning framework |
| `matplotlib` / `pandas` | Metrics logging and trade-off plots |
| `streamlit` | Optional results dashboard |
