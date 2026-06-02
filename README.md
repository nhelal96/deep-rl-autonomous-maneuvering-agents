# Deep RL Autonomous Maneuvering Agents

<p align="center">
  <img src="docs/images/banner.png" alt="Deep RL Autonomous Maneuvering Agents" width="650" />
</p>

This repository implements a deep reinforcement learning (RL) training platform for autonomous maneuvering agents. It features custom-designed visual simulator sandboxes (Gymnasium environments) and integrates model-free policy optimization algorithms (Proximal Policy Optimization and Soft Actor-Critic) to train agents to drive and navigate complex continuous action spaces.

---

## System Architecture

The project is structured into three main components representing custom simulation and deep policy optimization subsystems:

```
                  ┌───────────────────────┐
                  │       RL Agent        │
                  └───────────┬───────────┘
                              │
                       [Action Vector]
                              │
                              ▼
                  ┌───────────────────────┐
                  │  Simulator Subsystem  │
                  │ (Gym / CARLA Sandbox) │
                  └───────────┬───────────┘
                              │
                    ┌─────────┴─────────┐
                    ▼                   ▼
             ┌─────────────┐     ┌─────────────┐
             │ Observation │     │   Reward    │
             │  Generator  │     │ Calculator  │
             └──────┬──────┘     └──────┬──────┘
                    │                   │
             [State Vector s_t]  [Feedback r_t]
                    │                   │
                    └─────────┬─────────┘
                              │
                              ▼
                  ┌───────────────────────┐
                  │       RL Agent        │
                  └───────────────────────┘
```

1.  **`ball-blast-gym-env/`**: A custom-built 2D Gymnasium environment implementing physics and rendering (via the `p5` engine). It acts as an arcade control sandbox where agents learn survival strategies using raw visual frame matrices.
2.  **`carla-rl-ppo/`**: An autonomous driving agent trained in CARLA using a custom-implemented **Proximal Policy Optimization (PPO)** algorithm. It utilizes multi-modal network architectures mapping images and telemetry measurements to throttle/steering vectors.
3.  **`carla-rl-sac/`**: An autonomous driving agent trained in CARLA using the **Soft Actor-Critic (SAC)** maximum entropy framework, which optimizes continuous control policies with high sample efficiency.

---

## Subsystem Specifications

### 1. Custom Gymnasium Environment (Ball Blast)
*   **Action Space**: A discrete action space with two choices:
    $$\mathcal{A} \in \{0, 1\} \quad \text{(0: Move Left, 1: Move Right)}$$
*   **Observation Space**: Grayscale visual frame of shape $150\times200\times1$:
    $$\mathcal{S} \subseteq \mathbb{R}^{150 \times 200 \times 1} \quad \text{where } s_{i,j} \in [0, 255]$$
*   **Reward Function**: The reward $R_t$ encourages destroying balls while maintaining survival:
    $$R_t = \begin{cases} R_{\text{accumulated}} + 1 & \text{if a laser hit splits or destroys a ball} \\ R_{\text{accumulated}} & \text{otherwise} \end{cases}$$
    The episode terminates immediately if a ball collides with the player tank.

---

### 2. Proximal Policy Optimization (PPO) Formulations
PPO restricts large update steps in policy parameters $\theta$ by optimizing a clipped probability ratio objective:

$$L^{CLIP}(\theta) = \hat{\mathbb{E}}_t \left[ \min\left(r_t(\theta)\hat{A}_t, \, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\right) \right]$$

where:
*   $r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$ represents the likelihood ratio.
*   $\hat{A}_t$ is the estimated Generalized Advantage Estimate (GAE):
    $$\hat{A}_t = \sum_{l=0}^{\infty} (\gamma \lambda)^l \delta_{t+l}^V$$
    with TD residual $\delta_t^V = r_t + \gamma V(s_{t+1}) - V(s_t)$.
*   $\epsilon$ is the clipping threshold (default $\epsilon = 0.1$).

The joint objective minimizes value network loss while regularizing with policy entropy:
$$L(\theta, \phi) = L^{CLIP}(\theta) - c_1 L^{VF}(\phi) + c_2 S[\pi_\theta](s_t)$$

---

### 3. Soft Actor-Critic (SAC) Formulations
SAC optimizes a stochastic policy $\pi_\phi$ within a maximum entropy framework to encourage exploration and robustness:

$$J(\pi) = \sum_{t=0}^{T} \mathbb{E}_{(s_t, a_t) \sim \rho_\pi} \left[ r(s_t, a_t) + \alpha \mathcal{H}(\pi(\cdot \mid s_t)) \right]$$

where:
*   $\mathcal{H}(\pi(\cdot \mid s_t)) = -\int \pi(a \mid s_t) \log \pi(a \mid s_t) da$ is the entropy.
*   $\alpha$ is the entropy temperature parameter adjusted automatically by minimizing:
    $$J(\alpha) = \mathbb{E}_{a_t \sim \pi_t} \left[ -\alpha \left( \log \pi_t(a_t \mid s_t) + \mathcal{H}_{\text{target}} \right) \right]$$
*   **Soft Q-Update**: Updates double Q-networks by minimizing soft Bellman error:
    $$J_Q(\theta_i) = \mathbb{E} \left[ \frac{1}{2} \left( Q_{\theta_i}(s, a) - \left( r(s, a) + \gamma V(s') \right) \right)^2 \right]$$
    with target value network: $V(s') = \mathbb{E}_{a' \sim \pi_\phi} \left[ \min_{i=1,2} Q_{\bar{\theta}_i}(s', a') - \alpha \log \pi_\phi(a' \mid s') \right]$.

---

## File Structure

```
deep-rl-autonomous-maneuvering-agents/
├── README.md               # Main System Documentation
├── LICENSE                 # MIT License
├── .gitignore              # Global git ignore configurations
│
├── ball-blast-gym-env/      # Custom Gymnasium Simulation Subsystem
│   ├── ball.py             # Ball class handling physics and boundary bounces
│   ├── tank.py             # Player tank class handling movement and firing lasers
│   ├── env.py              # Gymnasium environment wrapper
│   ├── train.py            # Agent training script using Stable-Baselines
│   └── test.py             # Agent validation test script
│
├── carla-rl-ppo/            # Proximal Policy Optimization Driving Agent
│   ├── environment.py       # Wrapper mapping CARLA states to OpenAI Gym spaces
│   ├── feature_extractor.py # CNN feature extractor architecture definition
│   ├── model.py             # Actor-Critic network graphs and training operations
│   ├── runner.py            # Experience collector executing trajectories in CARLA
│   ├── T_policies.py       # Policy structure (multi-modal CNN + MLP)
│   ├── T_ppo2.py            # Core PPO learning algorithm loop
│   ├── T_train.py           # Training initialization and hyperparameter configs
│   └── T_test.py            # Evaluation script for trained models
│
└── carla-rl-sac/            # Soft Actor-Critic Driving Agent
    ├── environment.py       # Wrapper mapping CARLA simulation inputs to Gym states
    ├── sac.py               # Custom TensorFlow Soft Actor-Critic agent class
    ├── train.py             # Script initializing environment and starting training
    ├── test.py              # Model evaluation script
    └── resume.py            # Utility to resume training from checkpoints
```

---

## Getting Started

### Prerequisites
*   Python 3.8+
*   TensorFlow 1.14+ (or equivalent compatible with Stable-Baselines)
*   Gymnasium, OpenCV, NumPy, p5, stable-baselines3

### Running the System

#### Gymnasium Sandbox:
Run the DQN training loop in the custom Gymnasium environment:
```bash
cd ball-blast-gym-env
python train.py
```

#### CARLA Driving Environments:
Ensure a CARLA simulator instance is running, then launch the training scripts:
```bash
# Train PPO Agent
cd carla-rl-ppo
python T_train.py

# Train SAC Agent
cd carla-rl-sac
python train.py
```
