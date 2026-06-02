# Custom 2D Ball Blast Gymnasium Environment

This repository implements a custom **Gymnasium reinforcement learning environment** representing a 2D Ball Blast arcade game. The environment renders bouncing target balls and a player tank using the `p5` framework, processes visual observations as matrix inputs, and handles continuous or discrete action boundaries for deep reinforcement learning agents (e.g. Deep Q-Networks).

---

## Reinforcement Learning Architecture

The agent observes the processed visual matrix and outputs action controls:

```
       ┌────────────────────────┐
       │        RL Agent        │
       └───────────┬────────────┘
                   │
            [Discrete Action]
                   │
                   ▼
       ┌────────────────────────┐
       │    Environment Step    │
       └───────────┬────────────┘
                   │
                   ▼
       ┌────────────────────────┐
       │   Game Physics Engine  │
       └───────────┬────────────┘
                   │
         ┌─────────┴─────────┐
         ▼                   ▼
  ┌─────────────┐     ┌─────────────┐
  │ Observation │     │   Reward    │
  │  Generator  │     │ Calculator  │
  └──────┬──────┘     └──────┬──────┘
         │                   │
  [Grayscale Frame]   [Score Increment]
         │                   │
         ▼                   ▼
       ┌────────────────────────┐
       │        RL Agent        │
       └────────────────────────┘
```

---

## Gymnasium Specifications

### 1. Action Space
A discrete action space with two choices:
$$\mathcal{A} \in \{0, 1\}$$
*   `0`: Move Tank Left.
*   `1`: Move Tank Right.

### 2. Observation Space
Observations are represented as a grayscale visual frame of shape $150\times200\times1$:
$$\mathcal{S} \subseteq \mathbb{R}^{150 \times 200 \times 1} \quad \text{where } s_{i,j} \in [0, 255]$$
The grid is constructed by mapping bounding box coordinates (caching) from the game entities and scaling down the resolution to decrease training latency.

### 3. Reward Function
The reward $R_t$ encourages destroying balls while maintaining survival:

$$R_t = \begin{cases} R_{\text{accumulated}} + 1 & \text{if a laser hit splits or destroys a ball} \\ R_{\text{accumulated}} & \text{otherwise} \end{cases}$$

The episode terminates immediately (terminated is set to `True`) if a ball collides with the player tank.

---

## File Structure

```
ball-blast-gym-env/
├── ball.py         # Ball class handling physics and boundary bounces
├── tank.py         # Player tank class handling movement and firing lasers
├── env.py          # Gymnasium environment wrapper
├── train.py        # Agent training script using Stable-Baselines
└── test.py         # Agent validation test script
```

---

## Getting Started

### Prerequisites
*   Python 3.8+
*   Dependencies: `gymnasium`, `opencv-python`, `numpy`, `stable-baselines3`, `p5`

### Installation
Install the required dependencies:

```bash
pip install gymnasium opencv-python numpy stable-baselines3 p5
```

### Training the Agent
To train a modern Stable-Baselines3 PyTorch agent on this environment:

```python
import gymnasium as gym
from stable_baselines3 import DQN
from env import Env

# Initialize Gymnasium environment
env = Env(800, 600)

# Initialize DQN agent
model = DQN("CnnPolicy", env, verbose=1, buffer_size=10000)

# Start training
model.learn(total_timesteps=50000)

# Save agent
model.save("dqn_ball_blast")
```
