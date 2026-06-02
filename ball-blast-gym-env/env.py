import numpy as np
import cv2 as cv
import random as rnd
import gymnasium as gymnasium
from gymnasium import spaces
from tank import Tank
from ball import Ball

class Env(gymnasium.Env):
    """
    A custom Gymnasium environment representing the 2D Ball Blast arcade game.
    Observations are raw screen visual matrices (resized grayscale arrays of the game coordinates).
    Actions:
        0 - Move Left
        1 - Move Right
    """
    metadata = {'render.modes': ['human']}
    
    def __init__(self, width=800, height=600):
        super(Env, self).__init__()
        
        self.balls = []
        self.min_balls = 5
        self.reward = 0
        self.width = width
        self.height = height
        self.size = (height, width)
        self.obs_size = (150, 200, 1)
        
        # Action space: 0 = Left, 1 = Right
        self.action_space = spaces.Discrete(2)
        
        # Observation space: Grayscale game frame representation
        self.observation_space = spaces.Box(
            low=0, 
            high=255, 
            shape=self.obs_size, 
            dtype=np.uint8
        )
        
        self.cash = []
        self.tank = Tank(self.width / 2, self.height - 90, 30, 90, self.cash)
        self.generate_ball()

    def generate_ball(self, x=None, y=40, a=-80, r=100):
        if x is None:
            x = rnd.randint(0, self.width)
        b = Ball(self.cash, self.width, self.height, x, y, a, r)
        self.balls.append(b)

    def check_balls(self):
        i = 0
        while i < len(self.balls):
            ball = self.balls[i]
            for fire in self.tank.fires:
                b = ball.hit(fire)
                if b is not None:
                    rad, x1, x2, y, angle1, angle2 = b
                    if rad:
                        self.reward += 1
                        self.generate_ball(x1, y, angle1, rad)
                        self.generate_ball(x2, y, angle2, rad)
                        break
            
            if not ball.alive:
                self.destroy_ball(i)
            
            if len(self.balls) < self.min_balls:
                self.generate_ball()
            i += 1

    def destroy_ball(self, idx):
        self.balls.pop(idx)

    def update_balls(self):
        for ball in self.balls:
            ball.update()

    def is_done(self):
        return self.tank.hit(self.balls)

    def generate_data(self):
        data = np.zeros(self.size, dtype=np.uint8)
        for tp in self.cash:
            a, b = tp[0], tp[1]
            a = tuple(map(round, a))
            a = tuple(map(int, a))
            b = tuple(map(round, b))
            b = tuple(map(int, b))
            if a[0] < 0 or a[1] < 0:
                continue
            data[a[0]:a[1], b[0]:b[1]] = 255
        
        data = cv.resize(data, (self.obs_size[1], self.obs_size[0]))
        data = np.expand_dims(data, -1)
        return data

    def cashing(self):
        self.tank.cashing()
        for ball in self.balls:
            ball.cashing()

    def update(self, r):
        self.tank.update(r)
        self.update_balls()   
        self.check_balls()

    def reset(self, seed=None, options=None):
        """Resets the environment state to initial settings and returns observations and info dict."""
        super().reset(seed=seed)
        self.cash.clear()
        self.balls.clear()
        self.reward = 0
        self.tank = Tank(self.width / 2, self.height - 90, 30, 90, self.cash)
        self.generate_ball()
        
        data = self.generate_data()
        info = {}
        return data, info

    def step(self, r):
        """Advances the environment state by one timestep based on action r."""
        self.update(r)
        done = self.is_done()
        self.cashing()
        
        data = self.generate_data()
        self.cash.clear()
        
        terminated = done
        truncated = False
        info = {}
        
        return data, self.reward, terminated, truncated, info
