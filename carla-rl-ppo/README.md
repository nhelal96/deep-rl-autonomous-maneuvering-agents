# Autonomous Driving Agent using Proximal Policy Optimization (PPO) in CARLA

This repository implements a deep reinforcement learning driving agent trained in the CARLA simulator using a customized implementation of the **Proximal Policy Optimization (PPO)** algorithm. The agent observes the environment through camera images (raw visual frames) and telemetry measurements (speed, directional offsets) to predict throttle and steering commands.

---

## Architecture Design

The reinforcement learning pipeline uses a multi-modal neural network architecture:

```
  ┌─────────────────────┐       ┌─────────────────────┐
  │    Visual Input     │       │  Telemetry Input    │
  │ (Camera Frame Stack)│       │ (Speed, Yaw Errors) │
  └──────────┬──────────┘       └──────────┬──────────┘
             │                             │
             ▼                             ▼
  ┌─────────────────────┐       ┌─────────────────────┐
  │ CNN Image Encoder   │       │   MLP Measurement   │
  │ (Feature Map block) │       │   Feature Encoder   │
  └──────────┬──────────┘       └──────────┬──────────┘
             │                             │
             └──────────────┬──────────────┘
                            │
                            ▼
                ┌───────────────────────┐
                │ Concatenation Layer   │
                └───────────┬───────────┘
                            │
              ┌─────────────┴─────────────┐
              ▼                           ▼
  ┌──────────────────────┐    ┌──────────────────────┐
  │      Actor Head      │    │     Critic Head      │
  │ (Steer/Throttle mean)│    │ (State Value V(s))   │
  └──────────┬───────────┘    └──────────────────────┘
             │
      [Action Vectors]
             │
             ▼
  ┌──────────────────────┐
  │   CARLA Simulator    │
  └──────────────────────┘
```

---

## Mathematical Formulation

### 1. PPO Clipped Surrogate Objective
To prevent unstable policy updates in high-dimensional continuous action spaces, PPO constrains policy shifts using a clipped probability ratio objective:

$$L^{CLIP}(\theta) = \hat{\mathbb{E}}_t \left[ \min\left(r_t(\theta)\hat{A}_t, \, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\right) \right]$$

where:
*   $\theta$ represents the policy network parameters.
*   $r_t(\theta)$ is the likelihood ratio of the new policy relative to the old policy:
    $$r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$$
*   $\hat{A}_t$ is the estimated advantage at timestep $t$.
*   $\epsilon$ is the clipping threshold (set to $0.1$ in our implementation).

---

### 2. Advantage Estimation (Generalized Advantage Estimation - GAE)
To balance variance and bias in advantage estimates, Caesar utilizes GAE ($\lambda$):

$$\hat{A}_t = \sum_{l=0}^{\infty} (\gamma \lambda)^l \delta_{t+l}^V$$

where:
*   $\gamma$ is the discount factor (default $\gamma = 0.99$).
*   $\lambda$ is the GAE parameter (default $\lambda = 0.95$).
*   $\delta_t^V$ is the temporal difference (TD) residual:
    $$\delta_t^V = r_t + \gamma V(s_{t+1}) - V(s_t)$$
    with $V(s)$ representing the value function predicted by the critic network.

---

### 3. Total Loss Function
The actor and critic networks are optimized simultaneously by minimizing a joint loss function:

$$L(\theta, \phi) = L^{CLIP}(\theta) - c_1 L^{VF}(\phi) + c_2 S[\pi_\theta](s_t)$$

where:
*   $L^{VF}(\phi) = \hat{\mathbb{E}}_t \left[ (V_\phi(s_t) - V^{\text{target}}_t)^2 \right]$ is the Mean Squared Error (MSE) value loss.
*   $S[\pi_\theta](s_t)$ is an entropy regularization term that encourages exploration.
*   $c_1 = 0.5$ and $c_2 = 0.01$ are scaling coefficients.

---

## File Structure

```
carla-rl-ppo/
├── environment.py       # Wrapper mapping CARLA states to OpenAI Gym spaces
├── feature_extractor.py # CNN feature extractor architecture definition
├── model.py             # Actor-Critic network graphs and training operations
├── runner.py            # Experience collector executing trajectories in CARLA
├── T_policies.py       # Policy structure (multi-modal CNN + MLP)
├── T_ppo2.py            # Core PPO learning algorithm loop
├── T_train.py           # Training initialization and hyperparameter configs
├── T_test.py            # Evaluation script for trained models
├── LICENSE              # MIT License
└── .gitignore           # System file ignores
```

---

## Getting Started

### Prerequisites
*   CARLA Simulator (version 0.9.5)
*   Python 3.5+
*   TensorFlow 1.14+ (or equivalent compatible with Stable-Baselines)

### Training the Agent
1.  Launch the CARLA simulator server.
2.  Start the training script:

```bash
python T_train.py
```
