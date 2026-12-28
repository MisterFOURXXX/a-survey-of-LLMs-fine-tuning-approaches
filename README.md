# A Survey of LLM Fine-Tuning Approaches

> An end-to-end, reproducible research repository that implements, compares, and evaluates 4 core post-training approaches — supervised fine-tuning (SFT), direct preference optimization (DPO), reward modeling, and group relative policy optimization (GRPO) — for Large Language Models, all built on a single `google/gemma-3-270m` backbone and driven from YAML configs.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/pytorch-2.10%2B-ee4c2c.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/transformers-4.57-yellow.svg)](https://huggingface.co/docs/transformers)
[![TRL](https://img.shields.io/badge/trl-0.14.0-ff6f61.svg)](https://huggingface.co/docs/trl)
[![PEFT](https://img.shields.io/badge/peft-0.19-8a2be2.svg)](https://huggingface.co/docs/peft)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

---

## Abstract

This repository is a research-grade empirical survey of four core post-training approaches for Large Language Models: **Supervised Fine-Tuning (SFT)**, **Direct Preference Optimization (DPO)**, **Reward Modeling**, and **Group Relative Policy Optimization (GRPO)**. All experiments are conducted on a single small backbone (`google/gemma-3-270m`) driven entirely by YAML configuration files and executed through four dedicated training entry points, followed by a unified evaluation entry point. The only difference between two experiments is a single, version control configuration file. The work is positioned as a **reproducible systems study of the LLM post-training landscape**: rather than proposing a new algorithm, it characterises the mechanics, mathematical objectives, training-time metrics, and post-hoc evaluation behaviour of each approach under a fixed data pipeline and a fixed evaluation protocol. This repository makes four main contributions:
- A unified wrapper: A lightweight, consistent interface built across transformers, trl, and peft.
- A methodological reference: Detailed documentation covering the math and training dynamics behind SFT, LoRA/QLoRA, DPO, Reward Modeling, and GRPO.
- A standardized evaluation protocol: Consistent benchmarking using BLEU, ROUGE-L, Exact Match, and diagnostic length statistics.
- A reproducible pipeline: End-to-end reproducibility through pinned dependencies, seed control, YAML-driven orchestration, and version-detection guards to handle breaking renames in TRL.

**Keywords:** LLM fine-tuning, supervised fine-tuning, LoRA, QLoRA, DPO, reward modeling, Bradley-Terry, GRPO, preference optimization, reinforcement learning, empirical survey, reproducible ML.

---

## Table of Contents

- [Abstract](#abstract)
- [1. Introduction](#1-introduction)
  - [1.1 Motivation](#11-motivation)
  - [1.2 Objective and Research Gap](#12-objective-and-research-gap)
  - [1.3 Contributions](#13-contributions)
- [2. Foundations](#2-foundations)
  - [2.1 Supervised Fine-Tuning (SFT)](#21-supervised-fine-tuning-sft)
  - [2.2 LoRA and QLoRA — Parameter-Efficient SFT](#22-lora-and-qlora--parameter-efficient-sft)
  - [2.3 Direct Preference Optimization (DPO)](#23-direct-preference-optimization-dpo)
  - [2.4 Reward Modeling — Bradley-Terry and Plackett-Luce](#24-reward-modeling--bradley-terry-and-plackett-luce)
  - [2.5 Group Relative Policy Optimization (GRPO)](#25-group-relative-policy-optimization-grpo)
- [3. System Overview](#3-system-overview)
- [4. Methodology](#4-methodology)
  - [System Context](#system-context)
  - [4.1 Empirical Survey Methodology](#41-empirical-survey-methodology)
  - [4.2 Fixed Backbone and Fixed Evaluation Protocol](#42-fixed-backbone-and-fixed-evaluation-protocol)
  - [4.3 Comparison Protocol](#43-comparison-protocol)
  - [4.4 Training Metrics (per approach)](#44-training-metrics-per-approach)
  - [4.5 Evaluation Metrics](#45-evaluation-metrics)
- [5. Repository Structure, Installation, Usage, Configuration, and Reproducibility](#5-repository-structure-installation-usage-configuration-and-reproducibility)
  - [5.1 Repository Structure](#51-repository-structure)
  - [5.2 Environment Setup (Step-by-Step)](#52-environment-setup-step-by-step)
  - [5.3 Dataset Preparation](#53-dataset-preparation)
  - [5.4 Configuration System](#54-configuration-system)
  - [5.5 Running Experiments](#55-running-experiments)
  - [5.6 Reproducibility](#56-reproducibility)
- [6. Conclusion](#6-conclusion)
- [7. Ethics and Intended Use](#7-ethics-and-intended-use)
- [8. References](#8-references)
- [9. License](#9-license)
- [About](#about)

---

## 1. Introduction

This repository is an **empirical, reproducible survey** of four core post-training approaches for Large Language Models. Unlike a narrative survey that only summarises the literature, this project operationalises each of the four approaches as a runnable, YAML-driven experiment so that the reader can reproduce every result on a single consumer GPU. The repository is therefore both a **methodological reference** and a **working codebase**: the Foundations chapter documents the mathematical objectives of SFT, DPO, Reward Modeling, and GRPO, the Methodology chapter documents the training-time and post-hoc metrics, and the survey itself is conducted as a controlled empirical study.

Fine-tuning LLMs is a fast-moving field. Post-training spans standard supervised fine-tuning (SFT), parameter-efficient variants (LoRA and QLoRA), preference optimisation (DPO and its loss variants), reward modelling (Bradley-Terry and Plackett-Luce), and online reinforcement learning (GRPO). Each approach carries its own notation, loss functions, training-time diagnostics, and failure modes. The result is that practitioners often cannot tell which approach is appropriate for a given task, which metrics are comparable across approaches, and which configuration choices matter most.

This repository addresses that problem by **placing all four approaches on a common footing**: a single base model, a single dataset, a single data pipeline, a single evaluation protocol, and a single configuration system. The only thing that varies between two runs is a YAML file. This is the standard methodology of controlled empirical comparison, applied here to the LLM post-training design space.

### 1.1 Motivation

The post-training design space is large and fast-moving, spanning supervised fine-tuning, preference optimisation, reward modelling, and online reinforcement learning. Each approach uses different notation, different losses, different diagnostics, and different failure modes, and most published implementations are ad-hoc and not directly comparable. This repository responds by providing a single, reproducible, YAML-driven baseline that makes the design space legible and comparable, so that practitioners and future work can build on a documented common footing rather than on isolated implementations.

### 1.2 Objective and Research Gap

The objective is to **characterise the mechanics, training-time metrics, and post-hoc evaluation behaviour of each of the four core fine-tuning approaches under a fixed data pipeline and a fixed evaluation protocol**, and to make the entire survey reproducible on a single consumer GPU.

**Research Gap:** Existing LLM fine-tuning surveys are narrative: they summarise the literature but do not operationalise each method as a runnable, comparable experiment. Practitioners lack a documented, reproducible baseline that places SFT, DPO, Reward Modeling, and GRPO on a common backbone, common dataset, and common evaluation protocol. This repository addresses that gap by shipping each approach as a thin, uniform wrapper driven by a version-controlled YAML file, so that differences between experiments are attributable to the algorithms themselves rather than to divergent implementations or data pipelines.

### 1.3 Contributions

1. A unified, thin-wrapper implementation across `transformers`, `trl`, and `peft` so that all four approaches are comparable.
2. A detailed methodological reference (Chapter 2) documenting the mathematical objectives, training dynamics, and failure modes of SFT, LoRA/QLoRA, DPO, Reward Modeling, and GRPO.
3. A consistent evaluation protocol (Chapter 4) covering both training-time diagnostics and post-hoc generation metrics.
4. A controlled empirical survey methodology (Chapter 4) that fixes the backbone, dataset, data pipeline, and evaluation protocol across all approaches.
5. A fully reproducible engineering pipeline: pinned dependencies, seed control, YAML-driven orchestration, and version-detection guards for TRL's breaking renames.
6. An explicit ethics, licensing, and attribution statement for the dataset, base model, and code.

### 1.3.1 Project Overview

All experiments use:

| Component | Choice | Rationale |
|---|---|---|
| Base model | `google/gemma-3-270m` | Small enough to run on a single consumer GPU (T4, RTX 3060+), large enough to exhibit real fine-tuning dynamics. |
| Dataset | Kaggle StackSample (StackOverflow Q&A) | Real, noisy, license-friendly, and supports every downstream task (SFT, preference pairs, reward pairs, GRPO prompts). |
| Framework | `transformers==4.57`, `trl==0.14.0`, `peft==0.19` | Pinned for reproducibility across TRL's breaking renames (`max_seq_length` → `max_length`, `top_p` in GRPO, etc.). |
| Orchestration | YAML configs plus 4 dedicated training scripts | Every hyperparameter lives in one file; no magic numbers in code. |

The four approaches covered (matching the four training scripts under `scripts/`):

1. **Supervised Fine-Tuning (`train_sft.py`):** SFT, SFT+LoRA, and SFT+QLoRA.
2. **Preference Optimization (`train_dpo.py`):** DPO and config-driven preference-loss variants (sigmoid, IPO, ORPO, KTO, CPO).
3. **Reward Modeling (`train_reward.py`):** Bradley-Terry scalar reward modeling and Plackett-Luce ranking.
4. **Online Reinforcement Learning (`train_grpo.py`):** Group Relative Policy Optimization (GRPO).

Evaluation is unified under `evaluate.py`.

---

## 2. Foundations

This section gives the conceptual foundation, step-by-step mechanics, and mathematical formulations for each of the four implemented approaches. For each approach, we state the core idea, how it operates, what is trained versus frozen, the mathematical objectives, and an easy-to-understand breakdown of every term in each formula.

### 2.1 Supervised Fine-Tuning (SFT)

**Core Concept and Mechanics.** SFT adapts a pre-trained base model to follow instructions or imitate a specific target style. It teaches the model how to speak like an assistant, but it does not teach it which response is better when multiple valid answers exist.

**Data Preparation.** Inputs are formatted into sequences containing a prompt (instruction) $x$ and a completion (target response) $y$. The data pipeline frames StackOverflow questions and answers as Question: …\nAnswer: ….

**Masked Loss Calculation.** The entire sequence passes through the model, but loss is computed only on the target response tokens (labels = -100 on the prompt), ensuring the model is not penalized or rewarded for predicting the user's prompt text.

**Distribution Matching.** The model adjusts its parameters $\theta$ to maximize the probability of outputting the exact ground-truth tokens in sequence by minimizing the negative log-likelihood (NLL):

```math
\mathcal{L}_{\text{SFT}}(\theta) = -\sum_{t=1}^{T} \log p_{\theta}(y_t \mid x, y_{\lt t})
```

What each term means:

- $\mathcal{L}_{\text{SFT}}(\theta)$: The total training loss (mistake score) we want to make as small as possible.
- $\theta$: The model's internal learnable weights (parameters) being updated.
- $T$: The total number of tokens (words or word pieces) in the target answer.
- $y_t$: The exact correct token at position $t$ in the target answer.
- $x$: The input prompt (e.g., the StackOverflow question).
- $y_{\lt t}$: All the answer tokens that came before position $t$.
- $p_{\theta}(y_t \mid x, y_{\lt t})$: The probability the model assigns to guessing the exact right token $y_t$, given the prompt $x$ and the answer generated so far.
- $-\log(\cdot)$: Turns a probability into a penalty—if the model is very confident in the right word (probability close to 1), the penalty is close to 0; if it guesses wrong (probability close to 0), the penalty becomes huge.
- $\sum_{t=1}^{T}$: Adds up those penalties across every token in the answer.

**Training Dynamics.** Early steps reduce loss on high-frequency tokens (punctuation, common phrases) before adapting to task-specific lexical patterns. Because the loss is token-level cross-entropy, loss and eval_loss are directly interpretable as average negative log-likelihood per token; a gap between them indicates overfitting.

**Trainer:** the TRL supervised fine-tuning trainer.

### 2.2 LoRA and QLoRA — Parameter-Efficient SFT

**Core Concept and Mechanics.** LoRA is the parameter-efficient adapter mechanism used to run SFT on a consumer GPU. Instead of updating all parameters in a high-dimensional weight matrix $W_0 \in \mathbb{R}^{d \times k}$ during training, LoRA freezes $W_0$ and tracks updates through a low-rank decomposition $\Delta W = BA$, where $B \in \mathbb{R}^{d \times r}$, $A \in \mathbb{R}^{r \times k}$, and rank $r \ll \min(d, k)$.

**Matrix Decomposition.** Setting a low rank (e.g., $r = 8$, $\alpha = 32$) on a $4096 \times 4096$ matrix reduces trainable parameters from roughly 16 million down to roughly 65,000. Because intrinsic fine-tuning dimensionality is low, this gets within 1–2% of full fine-tuning performance using 0.5–2% of the parameters.

**Parallel Forward Pass.** Input vectors flow through the frozen base weights and the low-rank adapter path simultaneously:

```math
h = W_0 x + \frac{\alpha}{r} BAx
```

What each term means:

- $x$: The input vector entering the neural network layer.
- $h$: The final output vector leaving the layer.
- $W_0$: The original pre-trained weight matrix, which is completely frozen (not changed during training).
- $B$ and $A$: Two much smaller, trainable matrices whose product ($BA$) approximates the needed weight update $\Delta W$.
- $r$: The "rank" (the tiny inner width of $A$ and $B$), which controls how many trainable parameters the adapter has.
- $\alpha$: A constant scaling hyperparameter that controls how strongly the LoRA adapter's update influences the final output.
- $\frac{\alpha}{r}$: A scaling factor that keeps the magnitude of the updates stable even if you decide to change the rank $r$.

**Zero-Inference Overhead.** Upon completion, $BA$ can be permanently merged back into $W_0$, eliminating runtime latency.

**QLoRA 4-bit Quantization.** QLoRA compresses the frozen base model into 4-bit precision while maintaining trainable LoRA adapters in higher-precision 16-bit format:

- NormalFloat4 (NF4) Quantization: Maps parameters to 4-bit bins based on standard normal distribution quantiles, which is information-optimal for normally distributed neural network weights.
- Double Quantization: Quantizes the quantization scale factors themselves to save additional memory.
- On-the-Fly Dequantization: During the forward pass, 4-bit base weights are temporarily dequantized into 16-bit Brain Floating Point (BF16) format to compute activations with incoming vectors, added to the 16-bit LoRA adapter outputs, and immediately discarded from VRAM.
- Memory Savings: For a 7B parameter model, QLoRA drops training VRAM requirements from roughly 80 GB down to roughly 10 GB with no measurable quality loss.

**Trainer:** the PEFT adapter wrapper together with the TRL supervised fine-tuning trainer.

### 2.3 Direct Preference Optimization (DPO)

**Core Concept and Mechanics.** DPO aligns models with human preferences using paired comparison data (prompt $x$ with preferred completion $y_w$ and rejected completion $y_l$) without requiring a separate reward model or RL loop.

**Data Preparation.** The data pipeline constructs preference triples from StackOverflow answers to the same question, taking the highest-scoring answer as the chosen completion and the lowest-scoring answer as the rejected completion.

**Implicit Reward Modeling.** DPO reparameterizes the RLHF reward as a log-ratio of probability outputs relative to a frozen reference model $\pi_{\text{ref}}$.

**Direct Optimization.** Both completions pass through the active policy $\pi_{\theta}$ and frozen reference policy $\pi_{\text{ref}}$ simultaneously to compute log-likelihood ratios under the following objective:

```math
\mathcal{L}_{\text{DPO}}(\pi_{\theta}; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma \left( \beta \log \frac{\pi_{\theta}(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_{\theta}(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]
```

What each term means:

- $\mathcal{L}_{\text{DPO}}$: The loss we minimize to push the model toward preferring good answers over bad ones.
- $\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}[\cdot]$: The average taken across all preference examples in our dataset $\mathcal{D}$.
- $x, y_w, y_l$: The prompt ($x$), the winning / preferred answer ($y_w$), and the losing / rejected answer ($y_l$).
- $\pi_{\theta}(y \mid x)$: The probability assigned to answer $y$ by the active model we are currently training.
- $\pi_{\text{ref}}(y \mid x)$: The probability assigned to answer $y$ by the frozen, original reference model (used as an anchor so the model doesn't forget how to speak normally).
- $\log \frac{\pi_{\theta}(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$: How much more (or less) likely our trained model finds the answer compared to the original model.
- $\beta$: A "leash" parameter that controls how far the trained model is allowed to drift away from the reference model.
- $\sigma(\cdot)$: The sigmoid function, which squashes any number into a probability between 0 and 1. Inside the log-sigmoid, the formula compares the score boost of the winning answer against the losing answer.

**Log-Ratio Penalties.** The scaling parameter $\beta$ controls how far the active policy $\pi_{\theta}$ is allowed to drift from $\pi_{\text{ref}}$, preventing mode collapse or language degradation. The difference between the chosen and rejected implicit rewards is the preference margin that the loss maximizes.

**Loss Variants.** The DPO trainer supports selectable preference loss variants:

- IPO (Identity Preference Optimization): Prevents the "logit collapse" of standard DPO — where the probability gap between preferred and rejected completions is driven infinitely high, causing overconfidence — by replacing DPO's log-sigmoid loss with a regularized squared loss targeting a fixed margin.
- ORPO (Odds-Ratio Preference Optimization): Merges supervised fine-tuning and preference alignment into a single training step directly on a base model, eliminating the need for a frozen reference model and reducing VRAM usage by roughly 50% compared to DPO. Adds an odds-ratio penalty on the rejected response directly to the standard SFT negative log-likelihood loss:

```math
\mathcal{L}_{\text{ORPO}} = \mathcal{L}_{\text{SFT}}(y_w) + \lambda \cdot \mathcal{L}_{\text{OR}}
```

What each term means:

- $\mathcal{L}_{\text{SFT}}(y_w)$: The standard SFT loss that teaches the model to imitate the winning answer.
- $\mathcal{L}_{\text{OR}}$: The odds-ratio penalty, which compares the odds of generating the winning answer versus the losing answer and penalizes the model if the losing answer is too likely.
- $\lambda$: A weight controlling how strongly the odds-ratio penalty is balanced against the SFT loss.
- KTO (Kahneman-Tversky Optimization): Inspired by prospect theory in behavioral economics — which posits that humans weigh losses more heavily than gains — KTO optimizes models using pointwise binary feedback (individual responses labeled as "desirable" or "undesirable") rather than paired preferences ($y_w \succ y_l$). It evaluates completions against policy and reference models using asymmetric utility curves:

```math
\mathcal{L}_{\text{KTO}} = \lambda_D \cdot u_D + \lambda_U \cdot u_U
```

What each term means:

- $u_D$: The utility term for desirable (good) outputs, shaped as a gentler gain curve.
- $u_U$: The utility term for undesirable (bad) outputs, shaped as a steeper penalty curve so bad outputs are punished harder than good ones are rewarded.
- $\lambda_D, \lambda_U$: Balancing weights that control the relative importance of desirable versus undesirable examples (especially useful when your dataset has more of one label than the other).
- CPO (Contrastive Preference Optimization): A memory-efficient, reference-free alignment approach combining contrastive loss with a behavior-cloning (BC) regularizer:

```math
\mathcal{L}_{\text{CPO}} = \mathcal{L}_{\text{Contrast}} + \alpha \cdot \mathcal{L}_{\text{BC}}
```

What each term means:

- $\mathcal{L}_{\text{Contrast}}$: A contrastive loss that directly pushes the likelihood of chosen answers up and rejected answers down, without needing a second frozen reference model in memory.
- $\mathcal{L}_{\text{BC}}$: A behavior-cloning regularizer (essentially SFT loss on the chosen answers) that keeps the model anchored to high-quality text generation.
- $\alpha$: A weight controlling how strongly the behavior-cloning anchor is applied.

**Trainer:** the TRL direct preference optimization trainer using the sigmoid loss variant by default.

### 2.4 Reward Modeling — Bradley-Terry and Plackett-Luce

**Core Concept and Mechanics.** Reward modeling trains a dedicated evaluator model to assign a single scalar score to any prompt-response pair, reflecting human approval. It acts as an automated "judge" for downstream reinforcement learning steps such as GRPO.

**Data Preparation.** The data pipeline constructs preference pairs from StackOverflow answers to the same question, framing the task as predicting which answer has the higher human score.

**Architecture.** Uses a standard base language model fitted with a single-scalar output head (AutoModelForSequenceClassification(num_labels=1)), so that the final hidden state is projected to one scalar reward per prompt-response sequence.

**Bradley-Terry Preference Probability.** Predicts the probability that response $y_w$ is preferred over $y_l$ given prompt $x$:

```math
P(y_w \succ y_l \mid x) = \sigma\bigl(r_{\theta}(x, y_w) - r_{\theta}(x, y_l)\bigr)
```

What each term means:

- $P(y_w \succ y_l \mid x)$: The predicted probability that a human will prefer answer $y_w$ over answer $y_l$ for the same prompt $x$ (the $\succ$ symbol means "is preferred to").
- $r_{\theta}(x, y_w)$ and $r_{\theta}(x, y_l)$: The single numerical "quality scores" that the reward model assigns to the winning and losing answers, respectively.
- $\sigma(\cdot)$: The sigmoid function, which turns the score difference into a probability between 0 and 1. If the winning answer scores much higher than the losing answer, the probability approaches 1.

**Objective.** Trained by minimizing $-\log P(y_w \succ y_l \mid x)$, which is equivalent to a binary cross-entropy loss over the difference of scalar scores. Because the difference is invariant to a constant offset, the reward is identifiable only up to an additive shift, which is why mean_reward is monitored.

**Plackett-Luce Extension.** Generalizes Bradley-Terry pairwise preference modeling to evaluate ranked lists of $K$ candidate outputs ($y_1 \succ y_2 \succ \cdots \succ y_K$) generated for a single prompt. It evaluates multi-response rankings by computing softmax probabilities over candidate scores sequentially:

```math
P(\text{rank}) = \prod_{k=1}^{K} \frac{\exp\bigl(r_{\theta}(x, y_k)\bigr)}{\sum_{j \ge k} \exp\bigl(r_{\theta}(x, y_j)\bigr)}
```

What each term means:

- $P(\text{rank})$: The probability of getting the entire ranked order of answers from best ($y_1$) to worst ($y_K$).
- $K$: The total number of candidate answers being ranked.
- $r_{\theta}(x, y_k)$: The reward score assigned to the answer in rank position $k$.
- $\exp(\cdot)$: The exponential function ($e^x$), which makes all scores positive and amplifies higher scores so better answers stand out.
- $\frac{\exp(r_{\theta}(x, y_k))}{\sum_{j \ge k} \exp(r_{\theta}(x, y_j))}$: At each step $k$, this is the probability of picking the $k$-th best answer out of all the answers remaining in the pool (from position $k$ down to $K$).
- $\prod_{k=1}^{K}$: Multiplies those step-by-step probabilities together across the full ranking.

This increases sample efficiency by capturing richer human feedback structure per annotation batch.

**Trainer:** the TRL reward trainer.

### 2.5 Group Relative Policy Optimization (GRPO)

Core Concept and Mechanics. GRPO is an online reinforcement learning algorithm (popularized by DeepSeek-R1) that eliminates the secondary memory-heavy critic/value model by calculating baselines directly from a group of candidate outputs sampled for the same prompt.

**Data Preparation.** The data pipeline frames StackOverflow questions as prompts with reference answers, so reward functions can score generated completions for format, length, and non-repetition.

**Group Sampling.** For each prompt $x$, samples $G$ candidate completions.

**Reward Evaluation.** Scores completions using target reward functions — in this repository, length, format, and no-repetition reward functions defined in src/training/reward_funcs.py — or an external reward model.

**Normalized Advantage Calculation.** Calculates the advantage $\hat{A}_i$ for completion $i$ using its z-score relative to the group mean and standard deviation:

$$
\hat{A}_i = \frac{r_i - \mathrm{mean}(r_1, \dots, r_G)}{\mathrm{std}(r_1, \dots, r_G)}
$$

What each term means:

- $\hat{A}_i$: The advantage of the $i$-th generated answer—it tells the model whether that specific answer was better than average (positive number) or worse than average (negative number) compared to the other attempts in the same group.
- $r_i$: The raw reward score assigned to the $i$-th generated answer.
- $\mathrm{mean}(r_1, \dots, r_G)$: The average reward score across all $G$ answers generated for that prompt.
- $\mathrm{std}(r_1, \dots, r_G)$: The standard deviation (spread) of the reward scores in that group, which normalizes the advantage so updates stay stable regardless of whether the raw scores are huge or tiny.

Policy Update. The clipped policy-gradient objective drives updates, with a KL-divergence penalty to the reference policy preventing excessive drift. Because no critic network is trained, GRPO halves memory relative to actor-critic RL methods while retaining group-relative variance reduction.

Trainer: the TRL group relative policy optimization trainer. Reward Functions as defined in src/training/reward_funcs.py.

Important TRL 0.14.0 Gotchas. The GRPO configuration object does not accept top_p, max_length (use max_completion_length), or log_completions in this version. reward_funcs is a required positional argument.

---

## 3. System Overview

The repository is organised around a single principle: **each of the four approaches is exposed as a runnable experiment driven entirely by a YAML file**, and every experiment is compared against the others on a common footing. The experimental stack is fixed across all runs: `google/gemma-3-270m` as the base model; the Kaggle StackSample dataset (StackOverflow Q&A) as the data source; a pinned dependency stack of `transformers==4.57`, `trl==0.14.0`, and `peft==0.19`; and YAML configuration files plus four per-approach training scripts as the orchestration layer. Every approach is implemented as a thin wrapper around the corresponding trainer in `trl`, `peft`, or `transformers`, so the only thing that varies between two runs is a single, version-controlled YAML file.

The four training entry points are `train_sft.py` for supervised fine-tuning, `train_dpo.py` for direct preference optimization, `train_reward.py` for reward modeling, and `train_grpo.py` for group relative policy optimization. A fifth entry point, `evaluate.py`, performs unified post-hoc evaluation. The system boundary is the training and evaluation pipeline: the base model, the dataset, the data pipeline, the four trainers, the saved adapters and reward models, the training-time metrics, the post-hoc generation metrics, and the artefact suite. The codebase does not propose a new algorithm; it characterises the mechanics and behaviour of the four surveyed approaches under a fixed protocol.

---

## 4. Methodology

### System Context

#### Objective

Characterise the mechanics, training-time metrics, and post-hoc evaluation behaviour of SFT, DPO, Reward Modeling, and GRPO under a fixed data pipeline and a fixed evaluation protocol, and make the entire survey reproducible on a single consumer GPU with a pinned dependency stack, seed control, YAML-driven orchestration, and version-detection guards.

#### System Boundary

The survey covers the base model (`google/gemma-3-270m`), the Kaggle StackSample dataset and its cleaning and framing pipeline, the four per-approach trainers, the saved adapter and full-model artefacts, the training-time metrics logged by each trainer, the post-hoc generation metrics (BLEU, ROUGE-L, Exact Match) plus diagnostic length statistics, and the evaluation comparison outputs. It does **not** propose a new training algorithm, and it does not compare against external baselines outside the four surveyed approaches.

### 4.1 Empirical Survey Methodology

The repository is structured around a single principle: **each of the four approaches is exposed as a runnable experiment driven entirely by a YAML file**, and every experiment is compared against the others on a common footing. This is the standard methodology of controlled empirical comparison, applied to the LLM post-training design space.

Each approach in the survey is implemented as a thin wrapper around the corresponding trainer in `trl`, `peft`, or `transformers`. This design has three consequences:

1. **No approach-specific implementation drift.** Because every trainer delegates to the same upstream library, differences in observed behaviour are attributable to the algorithms themselves, not to divergent re-implementations.
2. **YAML is the single source of truth.** Every hyperparameter — model name, seed, LoRA rank, DPO beta, GRPO reward functions, batch size, learning rate — lives in a version-controlled YAML file. No magic numbers exist in code.
3. **Artifacts are uniform across approaches.** Every run writes to a dedicated output directory with the same structure (`adapter_config.json`, `adapter_model.safetensors`, tokenizer files, and — for the reward model — `model.safetensors`). This makes downstream evaluation and comparison mechanical.

### 4.2 Fixed Backbone and Fixed Evaluation Protocol

To make the comparison meaningful, the survey fixes the following across all experiments:

- **Base model:** `google/gemma-3-270m`, chosen because it runs on a single consumer GPU (T4, RTX 3060+) while still exhibiting real fine-tuning dynamics. Larger models would improve absolute quality but would sacrifice the accessibility that makes the survey reproducible.
- **Dataset:** Kaggle StackSample (StackOverflow Q&A). The dataset is real, noisy, license-friendly, and supports every downstream task format: SFT text, DPO pairs, reward-model pairs, and GRPO prompt plus reference. The top 200 highest-scoring questions are kept per run to keep training tractable.
- **Data pipeline:** HTML stripping, quality filtering (score greater than 5), inner join of questions and answers, and a task-specific framing step (SFT, DPO, reward, or GRPO). Splits are 80/10/10 by question ID.
- **Evaluation protocol:** Held-out test set, deterministic generation, and three standard metrics (BLEU, ROUGE-L, Exact Match) plus diagnostic length statistics.

Because the backbone, dataset, and evaluation protocol are identical across approaches, the observed differences are attributable to the training algorithms themselves rather than to confounds in the pipeline.

### 4.3 Comparison Protocol

The comparison protocol proceeds in two stages, mirroring the two families of metrics documented in Sections 4.4 and 4.5:

1. **Training-time diagnostics.** Each run logs an approach-specific family of metrics (cross-entropy loss for SFT, rewards/margins for DPO, accuracy and margins for Reward Modeling, reward/mean and reward/std for GRPO). These metrics are **not comparable across approaches** — their purpose is to verify that a specific run converged cleanly and that the training dynamics are consistent with the algorithm's theoretical behaviour.
2. **Post-hoc generation metrics.** Once every run has completed, `evaluate.py` loads each saved adapter or reward model and benchmarks it against the held-out test set. These metrics **are comparable across approaches** because the generation prompt, the decoding configuration, and the reference set are identical. The output is a single `evaluation_metrics.csv` and a `evaluation_comparison.png` visualisation.

This two-stage protocol separates "did the run converge?" from "is the resulting model good?", which prevents the common pitfall of conflating training dynamics with downstream quality.

### 4.4 Training Metrics (per approach)

Training-time metrics are recorded automatically during training to monitor whether the model is learning smoothly. They track optimization health, policy stability, and numerical convergence. Because the four approaches optimize fundamentally different objectives, these metrics are **not comparable across approaches** — their sole purpose is to verify that a specific run converged cleanly.

#### 4.4.1 SFT (and SFT+LoRA, SFT+QLoRA)

**What Supervised Fine-Tuning Is.** SFT adapts a pre-trained base model to follow instructions or adopt a target output style. It trains the model to predict the next token in reference answers given a prompt. It teaches the model how to structure responses like a helpful assistant, but it does not teach it which response is preferred when multiple valid answers exist.

**Logged Metrics:**

- **loss (Cross-Entropy Loss):** Measures how surprised the model is by the correct reference tokens. The model outputs a probability distribution over the vocabulary for each target word; this metric calculates the negative log probability assigned to the actual target word. Lower values mean the model is placing higher probability on the correct answer text.
- **eval_loss (Validation Loss):** The exact same cross-entropy calculation performed on a held-out validation dataset that the model never trains on. It tracks generalizability.
- **learning_rate:** Tracks the current step size used by the optimizer. It rises during the initial warmup phase to prevent early gradient shock, then gradually decays according to a cosine schedule to help the model settle into a stable local minimum.
- **grad_norm (Gradient L2 Norm):** Measures the overall magnitude of parameter updates across the network before gradient clipping is applied. Spikes in gradient norm indicate sudden instability, exploding gradients, or corrupted batch data.
- **epoch / step:** Step-level and pass-level progress counters tracking overall training duration.

#### 4.4.2 DPO (and Config-Driven Preference-Loss Variants)

**What DPO-Family Methods Are.** Direct Preference Optimization and its loss variants align models with human preferences using comparison data (a prompt alongside a winning response and a losing response). Instead of training a complex, secondary reinforcement learning reward model, DPO mathematically reparameterizes the preference problem, allowing the policy network itself to act as its own implicit reward model relative to a frozen reference model.

**Logged Metrics:**

- **rewards/chosen:** The implicit numeric score assigned to the preferred answer. It is computed from the log-ratio of the probability assigned to the chosen answer by the active model versus the probability assigned to it by the frozen reference model, scaled by a hyperparameter.
- **rewards/rejected:** The implicit numeric score assigned to the dispreferred answer. Computed similarly to the chosen reward, it tracks how much the active model favors or penalizes the rejected response relative to the reference base model.
- **rewards/margins:** The mathematical difference between the chosen reward and the rejected reward. This is the primary value the loss function maximizes; a steadily growing margin shows the model is successfully learning to distinguish good answers from bad ones.
- **rewards/accuracies:** The percentage of batch samples where the active model assigns a strictly higher implicit reward to the preferred completion than to the rejected completion.
- **logps/chosen:** The raw log-probability the model assigns to generating the exact sequence of tokens in the preferred completion. Tracking this ensures the model maintains overall text generation fluency and does not crash its probability distribution to exploit preference scores.
- **logps/rejected:** The raw log-probability assigned to the sequence of tokens in the rejected completion.
- **objective/kl (Kullback-Leibler Divergence):** Measures how much the active policy model's probability distribution has drifted away from the original frozen reference model. Bounded KL divergence prevents the model from "reward hacking" — generating degenerate, ungrammatical, or repetitive text just to score high preference margins.
- **loss:** The overall scalar training loss driving optimization.

**Variant-Specific Diagnostics:**

- **KTO:** Based on behavioral economics (Prospect Theory), KTO uses binary labels ("thumbs up" / "thumbs down") rather than paired A/B choices. Metrics are split by label: `rewards/desirable`, `rewards/undesirable`, `rewards/margins`, and `rewards/accuracies`.
- **ORPO:** Combines instruction fine-tuning and preference learning into a single step without needing a reference model. Logs two distinct loss terms: `loss/sft_loss` (which anchors general language modeling fluency) and `loss/odds_ratio_loss` (which penalizes the odds of generating rejected outputs).
- **CPO:** A memory-efficient, reference-free method that uses a contrastive loss paired with a behavior-cloning penalty. It logs `loss/contrastive` (which maximizes the gap between chosen and rejected outputs) and `loss/bc` (which forces the model to maintain high generation quality on the chosen completion).

#### 4.4.3 Reward Modeling (Bradley-Terry, Plackett-Luce)

**What Reward Models Are.** Reward modeling trains a dedicated evaluator model to assign a single scalar score to any prompt-response pair, reflecting human approval. Bradley-Terry reward models evaluate pair comparisons (A > B), while Plackett-Luce models generalize this mechanism to evaluate and rank lists of three or more completions simultaneously. The resulting model acts as an automated "judge" to guide downstream reinforcement learning algorithms like GRPO.

**Logged Metrics:**

- **accuracy:** The proportion of evaluated test pairs where the trained reward model successfully outputs a higher numerical score for the human-preferred response than for the rejected response.
- **rewards/margins:** The average numerical score gap between chosen and rejected responses across the current training batch.
- **rewards/chosen / rewards/rejected:** The raw scalar numbers output by the model's final score head for both classes.
- **loss:** The negative log-likelihood of correctly predicting the preference ordering.
- **mean_reward:** The average output score across all inputs. Used to verify that scores remain centered near zero rather than drifting to extreme positive or negative values.

#### 4.4.4 GRPO (Group Relative Policy Optimization)

**What GRPO Is.** GRPO is an online reinforcement learning algorithm (popularized by DeepSeek-R1) designed to eliminate the need for a memory-heavy critic network. For every prompt, the model generates a group of distinct candidate completions. It scores each completion using a Python reward function or a reward model, computes the average score of the group, and calculates each completion's advantage as its relative z-score above or below that group average.

**Logged Metrics:**

- **reward/mean:** The average score earned by all sampled completions across all prompts in the batch.
- **reward/std:** The standard deviation (spread) of scores within generated groups. A standard deviation near zero indicates that all completions in a group are receiving identical scores, which stops parameter updates completely.
- **kl:** The relative entropy shift measuring how far the policy model has drifted from the initial reference policy during RL exploration.
- **completions/mean_length:** The average length (in tokens) of the model's generated outputs. Monitoring this detects "verbosity hacking," where RL models learn that writing longer answers tricks the reward function into giving higher scores.
- **completions/max_length:** The length of the single longest generation in the batch, monitored to ensure outputs do not repeatedly hit the hard generation ceiling.
- **frac_reward_zero_std:** The proportion of prompts in a batch where all generated outputs received the exact same reward score. A high value means the reward function is either too easy (everything passes) or too difficult (everything fails).
- **loss:** The clipped policy-gradient loss driving policy parameter updates.
- **learning_rate:** The active step size following the decay schedule.

### 4.5 Evaluation Metrics

Once training completes, `evaluate.py` (or the evaluation notebook) loads every saved adapter checkpoint and benchmarks it against the held-out test set using three standard text-generation metrics and diagnostic length trackers.

#### 4.5.1 BLEU (Bilingual Evaluation Understudy)

**What It Is.** BLEU is a precision-focused text similarity metric originally designed for machine translation. It measures how many word sequences (single words, two-word pairs, three-word triplets, and four-word phrases) in the model's generated text appear in the human reference answer.

**How It Works Conceptually.**

- **Phrase Matching:** It checks 1-gram, 2-gram, 3-gram, and 4-gram phrase overlaps between prediction and reference.
- **Clipping:** To prevent cheating (e.g., repeating the same correct word over and over), word match counts are capped at the maximum number of times that word actually appears in the reference.
- **Brevity Penalty:** It applies an automatic penalty multiplier if the generated output is significantly shorter than the reference answer, preventing the model from achieving high precision by outputting only a single highly confident word.
- **Geometric Combination:** Precision scores across all phrase lengths are combined into a single geometric mean.

**Range.** Scale of `0.0` to `1.0` (after dividing the raw score by 100).

**Interpretation.** BLEU evaluates output precision — how much of what the model wrote matches the reference text exactly. Because it relies heavily on exact phrasing, it favors conservative, literal answers and heavily penalizes valid rephrasings that use alternative vocabulary.

#### 4.5.2 ROUGE-L (Recall-Oriented Understudy for Gisting Evaluation — Longest Common Subsequence)

**What It Is.** ROUGE-L is a recall-leaning text evaluation metric designed for summarization and open-ended text generation. It measures the length of the longest sequence of words that appear in both the generated text and the reference text in the exact same relative order, even if they are separated by other words.

**How It Works Conceptually.**

- **Sequence Order Alignment:** It identifies the longest common chain of words shared by both texts without requiring contiguous matching. For example, "The cat sat on mat" and "The small cat sat down on the mat" share a long ordered chain despite inserted adjectives.
- **Precision and Recall Calculation:** It computes two numbers: Sequence Precision (the length of the matching chain divided by total generated length) and Sequence Recall (the length of the matching chain divided by total reference length).
- **Harmonic Mean (F-Measure):** It balances precision and recall into a single harmonic F-measure score.

**Range.** Scale of `0.0` to `1.0`.

**Interpretation.** ROUGE-L evaluates content coverage and sentence structure. It measures how completely the model captured the core ideas of the reference text in logical order. It is far less brittle than BLEU regarding exact word choice because matching words do not need to sit directly next to one another.

#### 4.5.3 Exact Match (EM)

**What It Is.** Exact Match is a strict binary accuracy metric that checks whether the model's generated text is identical to the ground-truth reference text after basic string standardization.

**How It Works Conceptually.**

- **Text Normalization:** Lowercases all characters, strips leading and trailing space, and collapses multiple consecutive spaces or newline characters into single spaces.
- **Binary Comparison:** Returns a score of `1.0` if the normalized prediction string perfectly matches the normalized reference string, and `0.0` otherwise.
- **Dataset Averaging:** Calculates the overall fraction of identical predictions across the evaluation set.

**Range.** Scale of `0.0` to `1.0`.

**Interpretation.** The strictest generation metric available. It is suited only for closed-domain tasks with single canonical answers (such as multiple-choice classification labels, extraction tasks, or single-number math outputs). On open-ended technical generation tasks (such as writing code or answering StackOverflow questions), EM scores are expected to be 0.0, as there are infinitely many valid ways to write code or prose.

#### 4.5.4 Length Statistics (Diagnostic)

Along with text quality scores, the post-hoc evaluation script logs diagnostic structural statistics for every evaluated model output:

- **mean_length:** The average number of whitespace-separated words produced in generated responses.
- **max_length:** The token length of the single longest response produced across the test set.
- **n:** The total count of test samples evaluated.

**Failure Modes Revealed:**

- **Generation Truncation:** If `max_length` matches `max_new_tokens` continuously across many test samples, the model is failing to emit natural End-Of-Sequence (EOS) tokens, causing answers to cut off mid-sentence.
- **Verbosity Hacking:** If a fine-tuned model exhibits a dramatically larger `mean_length` than the human references, it has likely exploited reward setups that unintentionally favor long, wordy answers over concise ones.

---

## 5. Repository Structure, Installation, Usage, Configuration, and Reproducibility

### 5.1 Repository Structure

```
a-survey-of-LLMs-fine-tuning-approaches/
│
├── configs/                       # ★ The single source of truth for every run
│   ├── base.yaml                  # Shared defaults (model, seed, LoRA params)
│   ├── sft_lora.yaml              # One file per experiment
│   ├── sft_qlora.yaml
│   ├── dpo.yaml
│   ├── reward.yaml
│   ├── grpo.yaml
│   └── eval.yaml                  # Evaluation config (models, metrics, output path)
│
├── src/
│   ├── data/
│   │   ├── preprocess.py          # HTML stripping, quality filter, task framing
│   │   └── dataset.py             # index-safe train/validation splitting
│   │
│   ├── models/
│   │   ├── loaders.py             # tokenizer, causal LM, reward model, inference loader
│   │   └── peft.py                # LoRA wrapper (torchao-safe)
│   │
│   ├── training/
│   │   ├── sft.py                 # SFT training (driven by train_sft.py)
│   │   ├── dpo.py                 # DPO training (driven by train_dpo.py)
│   │   ├── reward.py              # Reward model training (driven by train_reward.py)
│   │   ├── reward_funcs.py        # GRPO reward callables (length, format, no_repetition)
│   │   └── grpo.py                # GRPO training (driven by train_grpo.py)
│   │
│   ├── eval/
│   │   ├── generate.py            # deterministic batch generation
│   │   ├── metrics.py             # BLEU / ROUGE-L / Exact Match
│   │   └── evaluate.py            # unified evaluation driven by configs/eval.yaml
│   │
│   └── utils/
│       ├── version.py             # version-detection flags (TRL, transformers)
│       ├── config.py              # TRL config builders (kwargs-safe)
│       ├── config_loader.py       # YAML loader with `defaults:` inheritance
│       └── seed.py                # set_seed
│
├── scripts/                       # CLI entry points (five scripts)
│   ├── train_sft.py               # python scripts/train_sft.py    --config configs/sft_lora.yaml
│   ├── train_dpo.py               # python scripts/train_dpo.py    --config configs/dpo.yaml
│   ├── train_reward.py            # python scripts/train_reward.py --config configs/reward.yaml
│   ├── train_grpo.py              # python scripts/train_grpo.py   --config configs/grpo.yaml
│   └── evaluate.py                # python scripts/evaluate.py     --config configs/eval.yaml
│
├── notebooks/
│   ├── 01_fine_tuning_comparison.ipynb   # End-to-end: data -> train all approaches
│   └── 02_evaluation_comparison.ipynb    # BLEU / ROUGE-L / EM benchmark + plots
│
├── data/
│   └── stackoverflow/
│       └── stacksample/           # Populated by the Kaggle download step
│           ├── Questions.csv
│           └── Answers.csv
│
├── outputs/                       # All trained adapters and reward models land here
│   ├── sft-lora/
│   ├── sft-qlora/
│   ├── dpo/
│   ├── reward/
│   ├── grpo/
│   ├── evaluation_metrics.csv
│   └── evaluation_comparison.png
│
├── requirements.txt
└── README.md
```

### 5.2 Environment Setup (Step-by-Step)

#### 5.2.1 Clone the repository

```bash
git clone https://github.com/<your-username>/a-survey-of-LLMs-fine-tuning-approaches.git
cd a-survey-of-LLMs-fine-tuning-approaches
```

#### 5.2.2 Create a Python environment

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
```

#### 5.2.3 Install pinned dependencies

The repository was developed and validated against the following pinned stack. **Do not upgrade TRL without updating `src/utils/version.py`** — TRL renames config fields between versions.

One-shot installation:

```bash
pip install -r requirements.txt
```

**Note on torchao.** Some environments ship a broken `torchao` build whose compiled extensions fail to load against PyTorch 2.10/2.11. The repo has a built-in guard (the version-detection module together with a torchao blocker guard in the notebook) that hides `torchao` from the import system. Optionally uninstall it:

```bash
pip uninstall -y torchao
```

#### 5.2.4 Set up the Kaggle API credentials

The StackSample dataset is downloaded from Kaggle. You must supply your own `kaggle.json` API token.

1. Log in to Kaggle → Account → **Create New API Token**. This downloads `kaggle.json` containing your username and API key.
2. Move it to the standard location:

```bash
pip install kaggle
mkdir -p ~/.kaggle
mv /your_download_path/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

On Windows, the file goes to `%USERPROFILE%\.kaggle\kaggle.json`.

3. Verify:

```bash
kaggle datasets list -s stacksample
```

The output should include `stackoverflow/stacksample`.

#### 5.2.5 Hugging Face access (optional)

Some gated models (e.g., Gemma) require a Hugging Face token. Export it:

```bash
export HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxx
```

### 5.3 Dataset Preparation

The repository uses the **StackSample** dataset (StackOverflow Questions + Answers, ~500K rows, CC-BY-SA 3.0). Only the top 200 highest-scoring questions are kept per run to keep training tractable.

#### 5.3.1 Download

From the repository root:

```bash
# Download and extract into data/stackoverflow/stacksample/
python -m src.data.download
```

Or manually:

```python
import kaggle
kaggle.api.authenticate()
kaggle.api.dataset_download_files(
    "stackoverflow/stacksample",
    path="/a-survey-of-LLMs-fine-tuning-approaches/data",
    unzip=True
)
```

After this the dataset directory contains `Questions.csv` and `Answers.csv`.

#### 5.3.2 Raw schema

| File | Columns used |
|---|---|
| `Questions.csv` | `Id`, `Title`, `Body`, `Score` |
| `Answers.csv` | `Id`, `ParentId`, `Body`, `Score` |

#### 5.3.3 Cleaning pipeline (in `src/data/preprocess.py`)

1. **HTML stripping** — BeautifulSoup removes `<p>`, `<code>`, etc.
2. **Quality filter** — keep only rows with `Score > 5`.
3. **Join** — `Answers.ParentId == Questions.Id` (inner join).
4. **Approach-specific framing:**
   - **SFT** → `Question: …\nAnswer: …`
   - **DPO** → `{prompt, chosen, rejected}` by max/min score per question
   - **Reward** → all-pairs tournament per question
   - **GRPO** → `{prompt, reference}` only
5. **Split** — 80/10/10 by question ID (train/val/test).

#### 5.3.4 Why splits are done on the DataFrame, not on the Dataset

The dataset conversion from a pandas DataFrame with index preservation disabled discards the original index, so the pattern

```python
train = Dataset.from_pandas(df.sample(frac=0.8))
val   = Dataset.from_pandas(df.drop(train.to_pandas().index))   # ← KeyError
```

is a classic bug. The repository instead uses the index-safe train-validation dataset helper in `src/data/dataset.py`, which takes the DataFrame, a fraction, and a seed — splitting the DataFrame first and converting to a `Dataset` afterwards.

### 5.4 Configuration System

Every hyperparameter lives in YAML, never in Python. The loader (`src/utils/config_loader.py`) supports `defaults:` inheritance so approach-specific files only override what differs from `base.yaml`.

#### 5.4.1 Example — `configs/base.yaml`

```yaml
seed: 42
report_to: "none"
fp16: false
bf16: false
gradient_checkpointing: true

model_name: "google/gemma-3-270m"
data_dir: "data/stackoverflow/stacksample"

lora:
  r: 8
  alpha: 32
  dropout: 0.05
  target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
```

#### 5.4.2 Example — `configs/sft_lora.yaml`

```yaml
defaults: [base]

method: sft
output_dir: "outputs/sft-lora"
use_lora: true
qlora: false

max_seq_length: 256
dataset_text_field: "text"
packing: false

epochs: 1
batch_size: 4
grad_accum: 2
lr: 2.0e-4
logging_steps: 5
eval_strategy: "epoch"
save_strategy: "epoch"
```

#### 5.4.3 Loading programmatically

```python
from src.utils.config_loader import load_config

cfg = load_config("configs/grpo.yaml")
print(cfg["model_name"], cfg["num_generations"], cfg["reward_funcs"])
# -> google/gemma-3-270m 4 ['length', 'format', 'no_repetition']
```

All `defaults:` chains are resolved recursively and deep-merged.

### 5.5 Running Experiments

#### 5.5.1 CLI (recommended for reproducibility)

```bash
# 1. Supervised Fine-Tuning (train_sft.py)
python scripts/train_sft.py    --config configs/sft_lora.yaml
python scripts/train_sft.py    --config configs/sft_qlora.yaml

# 2. Preference optimization (train_dpo.py)
python scripts/train_dpo.py    --config configs/dpo.yaml

# 3. Reward modeling (train_reward.py)
python scripts/train_reward.py --config configs/reward.yaml

# 4. Online RL — GRPO (train_grpo.py)
python scripts/train_grpo.py   --config configs/grpo.yaml

# 5. Unified evaluation (evaluate.py)
python scripts/evaluate.py     --config configs/eval.yaml
```

#### 5.5.2 From a notebook

Open `notebooks/01_fine_tuning_comparison.ipynb`. It walks through:

1. Environment check and quiet-mode setup.
2. Data loading (Kaggle download and split).
3. All four trainings — SFT, DPO, Reward Modeling, and GRPO — each driven by its YAML.
4. A final summary table of where each artefact landed.

Every training call has the same shape: load the configuration with the configuration loader, then call the approach-specific training function from `src/training/` with the configuration object and the train and validation datasets.

#### 5.5.3 Output artefacts

Every run writes to the `output_dir` declared in the YAML:

```
outputs/sft-lora/
├── adapter_config.json         # PEFT adapter metadata
├── adapter_model.safetensors   # the trained adapter (~50 MB)
├── tokenizer.json
├── tokenizer_config.json
└── special_tokens_map.json
```

Full models (the Reward model) additionally include `model.safetensors`.

### 5.6 Reproducibility

The repository is designed as a reproducible empirical survey. Reproducibility is enforced through pinned dependencies (`transformers==4.57`, `trl==0.14.0`, `peft==0.19`), seed control, YAML-driven orchestration, version-detection guards for TRL's breaking renames, and uniform output artefacts across approaches. Every experiment is re-runnable on a single consumer GPU from a version-controlled YAML file, and every downstream evaluation is mechanical because all adapters share the same artefact structure. The repository documents the exact commands for environment setup, dataset preparation, configuration, and running the four training scripts plus evaluation, and it includes two notebooks — one for end-to-end training and one for the BLEU/ROUGE-L/EM benchmark with plots — so that the survey can be re-executed without manual intervention.

---

## 6. Conclusion

This repository provides a **reproducible empirical survey** of the four core LLM post-training approaches — supervised fine-tuning (with LoRA and QLoRA), direct preference optimisation (with config-driven loss variants), reward modelling, and group relative policy optimization — implemented as five entry-point scripts (`train_sft.py`, `train_dpo.py`, `train_reward.py`, `train_grpo.py`, and `evaluate.py`). By fixing the backbone, dataset, data pipeline, and evaluation protocol — and by driving every experiment from a single YAML file — the survey makes the post-training design space legible and comparable.

Key observations from the survey:

- **The four approaches are structurally distinct.** SFT optimises token-level likelihood, DPO optimises implicit preference margins against a frozen reference, Reward Modeling learns a scalar judge from pairwise comparisons, and GRPO optimises group-normalised advantages without a critic network.
- **Training-time metrics are approach-specific and not comparable.** `loss` in SFT, `rewards/margins` in DPO, `accuracy` in Reward Modeling, and `reward/std` in GRPO each measure a different underlying objective. Their purpose is convergence verification, not cross-approach comparison.
- **Post-hoc generation metrics are comparable when the protocol is fixed.** BLEU, ROUGE-L, and Exact Match are meaningful across approaches only when the generation prompt, decoding configuration, and reference set are identical.
- **Diagnostic length statistics reveal failure modes that quality metrics miss.** Generation truncation and verbosity hacking both surface in `mean_length` and `max_length` before they surface in BLEU or ROUGE.
- **Reproducibility requires discipline at the boundary.** Pinned dependencies, version-detection guards for TRL's breaking renames, seed control, and YAML-driven orchestration are all necessary conditions for the survey to be re-runnable on a different machine.

The repository is designed as a **research artefact**: each of the four approaches is documented at the level of mathematical objective and training dynamic, every run is driven by a version-controlled configuration file, and every artefact is written to a uniform output directory so that downstream evaluation is mechanical. It is intended to be forked, extended with new approaches, and reused as a baseline for future work in the LLM post-training design space.

---

## 7. Ethics and Intended Use

This repository is intended **strictly for academic and educational research**: to provide a reproducible empirical survey of four core LLM post-training approaches — SFT, DPO, Reward Modeling, and GRPO — on a single consumer GPU. The methods and metrics are documented patterns already present in the public literature, and the repository does not introduce novel attack vectors or dual-use capabilities.

**Do not** present the survey's numbers as a leaderboard across approaches without respecting the two-stage comparison protocol: training-time metrics are approach-specific and not comparable, and only post-hoc generation metrics under the fixed evaluation protocol are comparable across approaches.

**Dataset and model terms.** StackSample is distributed under **CC-BY-SA 3.0**; respect its attribution requirements. `google/gemma-3-270m` is distributed under **Google's Gemma Terms of Use**. If you fork this repository, preserve the attribution and licensing sections that accompany the dataset and base model.

If you use this repository for academic work, please cite the methods it implements and note that the survey is a methodological reference, not a benchmark leaderboard.

---

## 8. References

If you use this repository for academic work, please cite the methods it implements. Selected references:

1. Hu, E. J., Shen, Y., Wallis, P., et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.* arXiv:2106.09685.
2. Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs.* arXiv:2305.14314.
3. Rafailov, R., Sharma, A., Mitchell, E., et al. (2023). *Direct Preference Optimization: Your Language Model is Secretly a Reward Model.* arXiv:2305.18290.
4. Christiano, P. F., Leike, J., Brown, T., et al. (2017). *Deep Reinforcement Learning from Human Preferences.* NeurIPS.
5. Ouyang, L., Wu, J., Jiang, X., et al. (2022). *Training Language Models to Follow Instructions with Human Feedback.* NeurIPS.
6. Shao, Z., Wang, P., Zhu, Q., et al. (2024). *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.* arXiv:2402.03300.
7. Ethayarajh, K., Xu, W., Muennighoff, N., et al. (2024). *KTO: Model Alignment as Prospect Theoretic Optimization.* arXiv:2402.01306.
8. Hong, J., Lee, N., & Thorne, J. (2024). *ORPO: Monolithic Preference Optimization without Reference Model.* arXiv:2403.07691.
9. Azar, M. G., Rowland, M., Piot, B., et al. (2023). *A General Theoretical Paradigm to Understand Learning from Human Preferences (IPO).* arXiv:2310.12036.
10. Xu, H., Sharaf, A., Chen, Y., et al. (2024). *Contrastive Preference Optimization (CPO).* arXiv:2401.08417.
11. Schulman, J., et al. (2017). *Proximal Policy Optimization Algorithms.* arXiv:1707.06347.
12. Papineni, K., et al. (2002). *BLEU: a Method for Automatic Evaluation of Machine Translation.* ACL.
13. Lin, C.-Y. (2004). *ROUGE: A Package for Automatic Evaluation of Summaries.* ACL Workshop.
14. Rajbhandari, S., et al. (2020). *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models.* SC20.
15. Sculley, D., et al. (2015). *Hidden Technical Debt in Machine Learning Systems.* NeurIPS.
16. Garg, S., et al. (2021). *MLOps: Continuous Delivery and Automation Pipelines in Machine Learning.* arXiv:2105.06417.
17. Peng, R. D. (2011). *Reproducible Research in Computational Science.* Science.
18. Stodden, V., et al. (2016). *Enhancing Reproducibility for Computational Methods.* Science.
19. Rule, A., et al. (2018). *Ten Simple Rules for Reproducible Research in Jupyter Notebooks.* arXiv:1810.08055.

Additional resources referenced by the original project:

- Hugging Face `transformers`, `trl`, `peft`, `datasets`, and `accelerate` documentation.
- Kaggle StackSample dataset documentation.
- Google Gemma 3 documentation and terms of use.

---

## 9. License

MIT License — see `LICENSE` file for details.

**Acknowledgements**

- **Code:** MIT License.
- **Dataset:** StackSample is distributed under **CC-BY-SA 3.0**; respect its attribution requirements.
- **Base model:** `google/gemma-3-270m` is distributed under **Google's Gemma Terms of Use**.
- Built on the shoulders of the `transformers`, `trl`, `peft`, `datasets`, and `accelerate` teams at Hugging Face.

Provided for academic and educational research use. If you fork this repository, preserve the attribution and licensing sections that accompany the dataset and base model.

*Last updated: 2026 — for issues, please open a GitHub Issue or submit a PR.*

---

## About

This repository is maintained as a **reproducible academic research artefact** and a **methodological reference** for the LLM post-training design space. It is intended to support:

- **Comparative empirical studies** of supervised fine-tuning, direct preference optimisation, reward modelling, and GRPO on a common footing.
- **Educational use** as a working codebase that operationalises the mathematical objectives documented in the Foundations chapter.
- **Extension** with new loss variants, new backbones, and new evaluation metrics through the YAML configuration system and the five CLI entry points (`train_sft.py`, `train_dpo.py`, `train_reward.py`, `train_grpo.py`, `evaluate.py`).
- **Reproducibility audits** of the surveyed approaches, using the pinned dependency stack and the version-detection guards for TRL's breaking renames.

The repository is designed to be forked, extended, and adapted to new domains. It is a **survey as an artefact**: not only a summary of the field, but a working baseline that the field can build on.
