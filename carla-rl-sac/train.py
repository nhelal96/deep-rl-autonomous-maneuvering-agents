from stable_baselines.sac.policies import CnnPolicy
from environment import CarlaEnv
from sac import SAC


env=CarlaEnv(0)
model = SAC(CnnPolicy, env, verbose=2,train_freq=128)
model.learn(total_timesteps=20000)
import os
os.makedirs("checkpoints", exist_ok=True)
model.save("checkpoints/SAC_town02-crucial-20000")

