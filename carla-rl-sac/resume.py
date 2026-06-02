from stable_baselines.sac.policies import CnnPolicy
from sac import SAC
from environment import CarlaEnv


env=CarlaEnv(0)
model = SAC.load("/home/colab/Desktop/checkpoints/SAC_town02-crucial-20000")
model.set_env(env)
model.learn(total_timesteps=20000)
model.save("/home/colab/Desktop/checkpoints/SAC_town02-crucial-40000")

