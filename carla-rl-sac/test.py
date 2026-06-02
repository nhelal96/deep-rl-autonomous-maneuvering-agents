from sac import SAC
from environment import CarlaEnv

env=CarlaEnv(0)
model = SAC.load("weights/SAC_carla-with_lanes")

# Enjoy trained agent
print('end of training')
obs = env.reset()
while True:
    action, _states = model.predict(obs)
    obs, rewards, dones, info = env.step(action)
    env.render()
    if dones:
        obs=env.reset()