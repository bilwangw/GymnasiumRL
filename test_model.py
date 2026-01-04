import gymnasium as gym
import numpy as np
from collections import defaultdict
from tqdm import tqdm
import matplotlib.pyplot as plt
import time
import torch
import torch.nn as nn
import torch.optim as optim
import random
from cart import SimpleNN

# Path to model to load
path = "lunarlander2.pt"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# env = gym.make("CartPole-v1", render_mode = "human")

env = gym.make("LunarLander-v3", continuous=False, gravity=-11.0,

               enable_wind=True, wind_power=15.0, turbulence_power=1.5, render_mode="human")

input_size = env.observation_space.shape[0]
num_actions = env.action_space.n

model = SimpleNN(input_size, num_actions)
loaded = torch.load(path)
model.load_state_dict(loaded)
model.eval()
model.to(device)

i = 0

with torch.no_grad():
    while True:
        obs, info = env.reset()
        done = False
        rwd = 0
        while not done:
            state_tensor = torch.FloatTensor(obs).unsqueeze(0)

            action = model(state_tensor).argmax().item()

            next_obs, reward, terminated, truncated, info = env.step(action)


            obs = next_obs
            done = terminated or truncated
            rwd += reward
        i += 1
        print(f"Iteration: {i}, reward: {rwd}", end="\r")