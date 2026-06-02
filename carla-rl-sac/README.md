# Autonomous Driving Agent using Soft Actor-Critic (SAC) in CARLA

This repository contains a deep reinforcement learning driving agent trained in the CARLA simulator using the **Soft Actor-Critic (SAC)** algorithm. SAC is an off-policy actor-critic model that optimizes the policy within a **maximum entropy framework**, improving sample efficiency and exploration stability in continuous action spaces (steering and throttle).

---

## Architectural Design

The learning architecture consists of three neural networks optimized concurrently: a stochastic policy (actor) and double Q-value function approximators (critics).

```
                   ┌───────────────────┐
                   │    State Input    │
                   └─────────┬─────────┘
                             │
            ┌────────────────┼────────────────┐
            ▼                ▼                ▼
     ┌─────────────┐  ┌─────────────┐  ┌─────────────┐
     │Actor Policy │  │  Critic Q1  │  │  Critic Q2  │
     │  (\pi_\phi) │  │  (Q_\theta1)│  │  (Q_\theta2)│
     └──────┬──────┘  └──────┬──────┘  └──────┬──────┘
            │                │                │
            │  [Action a_t]  │                │
            ├───────────────►│◄───────────────┤
            ▼                                 ▼
     ┌─────────────┐                   ┌─────────────┐
     │ CARLA Steps │                   │ Target Val  │
     │  in Env     │                   │  (V_\bar{\psi})│
     └─────────────┘                   └─────────────┘
```

---

## Mathematical Formulation

### 1. Maximum Entropy RL Objective
Unlike standard RL which focuses solely on maximizing expected cumulative reward, SAC incorporates a policy entropy penalty $\mathcal{H}$ to prevent premature convergence and encourage policy exploration:

$$J(\pi) = \sum_{t=0}^{T} \mathbb{E}_{(s_t, a_t) \sim \rho_\pi} \left[ r(s_t, a_t) + \alpha \mathcal{H}(\pi(\cdot \mid s_t)) \right]$$

where:
*   $\mathcal{H}(\pi(\cdot \mid s_t)) = -\int \pi(a \mid s_t) \log \pi(a \mid s_t) da$ is the entropy of the policy.
*   $\alpha$ is the entropy temperature parameter (determining the relative importance of the entropy term vs the reward).

---

### 2. Soft Q-Function Backups (Double Q-Learning)
To reduce value overestimation bias, SAC updates two independent Soft Q-networks ($Q_{\theta_1}$ and $Q_{\theta_2}$) towards a shared value target. The soft Bellman backup target is defined as:

$$\hat{Q}(s, a) = r(s, a) + \gamma (1 - d) V_{\bar{\psi}}(s')$$

where the target state-value function $V_{\bar{\psi}}$ is approximated using target network weights:
$$V_{\bar{\psi}}(s') = \mathbb{E}_{a' \sim \pi_\phi} \left[ \min_{i=1,2} Q_{\bar{\theta}_i}(s', a') - \alpha \log \pi_\phi(a' \mid s') \right]$$

The parameters $\theta_i$ are updated by minimizing the soft Bellman error:
$$J_Q(\theta_i) = \mathbb{E}_{(s, a, r, s', d) \sim \mathcal{D}} \left[ \frac{1}{2} \left( Q_{\theta_i}(s, a) - \hat{Q}(s, a) \right)^2 \right]$$

---

### 3. Policy Optimization (Actor Update)
The policy parameters $\phi$ are optimized to maximize the expected value of actions while maintaining high entropy:

$$J_\pi(\phi) = \mathbb{E}_{s \sim \mathcal{D}, a \sim \pi_\phi} \left[ \alpha \log \pi_\phi(a \mid s) - \min_{i=1,2} Q_{\theta_i}(s, a) \right]$$

Using the reparameterization trick, the action is sampled as $a_t = f_\phi(\epsilon_t; s_t)$ where $\epsilon_t \sim \mathcal{N}(0, \mathbf{I})$, allowing gradients to flow back through the stochastic policy.

---

### 4. Automatic Entropy Tuning
The entropy temperature $\alpha$ is adjusted automatically during training by minimizing the following objective function:

$$J(\alpha) = \mathbb{E}_{a_t \sim \pi_t} \left[ -\alpha \left( \log \pi_t(a_t \mid s_t) + \mathcal{H}_{\text{target}} \right) \right]$$

where $\mathcal{H}_{\text{target}} = -\dim(\mathcal{A})$ is the target entropy value.

---

## File Structure

```
carla-rl-sac/
├── environment.py   # Wrapper mapping CARLA simulation inputs to Gym states
├── sac.py           # Custom TensorFlow Soft Actor-Critic agent class
├── train.py         # Script initializing environment and starting training
├── test.py          # Model evaluation script
├── resume.py        # Utility to resume training from checkpoints
├── common.py        # Helper utilities
├── LICENSE          # MIT License
└── .gitignore       # System file ignores
```

---

## Getting Started

### Prerequisites
*   CARLA Simulator (version 0.9.5)
*   Python 3.5+
*   TensorFlow 1.14+ (or equivalent compatible with Stable-Baselines)

### Run Training
1.  Launch the CARLA simulator server.
2.  Start the training loop:

```bash
python train.py
```
