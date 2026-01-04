import gymnasium as gym
import numpy as np
from collections import defaultdict
from tqdm import tqdm
import matplotlib.pyplot as plt
import time

import os

from tilecoder import TileCoder

# Create our training environment - a cart with a pole that needs balancing
env = gym.make("CartPole-v1")

state_range = [
    (-4.8, 4.8),  # Example state bounds for position or velocity
    (-5.0, 5.0),  # Example unbounded state, clipped to [-5, 5] range
    (-0.41887903, 0.41887903),  # Example bounded angle range
    (-5.0, 5.0)   # Another unbounded state, clipped to [-5, 5]
]

action_range = (0,1)

class CartPoleAgent:
    def __init__(
        self,
        env: gym.Env,
        learning_rate: float,
        initial_epsilon: float,
        epsilon_decay: float,
        final_epsilon: float,
        discount_factor: float = 0.95,
        tilecoder = TileCoder(256,256,state_range,action_range)
    ):
        self.env = env


        # Q-table: maps (state, action) to expected reward
        # defaultdict automatically creates entries with zeros for new states
        self.q_values = tilecoder

        self.lr = learning_rate
        self.discount_factor = discount_factor  # How much we care about future rewards

        # Exploration parameters
        self.epsilon = initial_epsilon
        self.epsilon_decay = epsilon_decay
        self.final_epsilon = final_epsilon

        # Track learning progress
        self.training_error = []

    def get_action(self, obs: tuple[float, float, float, float]) -> int:
        """Choose an action using epsilon-greedy strategy.

        Returns:
            action: 0 (left) or 1 (right)
        """
        # With probability epsilon: explore (random action)
        if np.random.random() < self.epsilon:
            return self.env.action_space.sample()

        # With probability (1-epsilon): exploit (best known action)
        else:
            return int(np.argmax([self.q_values.get_q_value(obs, a) for a in [0,1]]))
        
    def update(
        self,
        obs: tuple[float, float, float, float],
        action: int,
        reward: float,
        terminated: bool,
        next_obs: tuple[int, int, bool],
    ):
        """Update Q-value based on experience.

        This is the heart of Q-learning: learn from (state, action, reward, next_state)
        """

        s, a, r, ns, d = obs, action, reward, next_obs, terminated
        target = r + self.discount_factor * (0 if d else np.max([self.q_values.get_q_value(ns, a) for a in [0,1]]))
        self.q_values.update_q_value(s, a, target, alpha = self.lr)

    def decay_epsilon(self):
        """Reduce exploration rate after each episode."""
        self.epsilon = max(self.final_epsilon, self.epsilon - self.epsilon_decay)

episodes = 5000

rwds = []

agent = CartPoleAgent(
    env=env,
    learning_rate=0.005,
    initial_epsilon=1.0,
    epsilon_decay=1/(episodes / 2),
    final_epsilon=0.05,
    discount_factor=0.6
)

max_reward = 0

start = time.time()
for i in tqdm(range(episodes)):
    obs, info = env.reset()
    episode_over = False
    rwd = 0

    while not episode_over:
        # Choose an action: 0 = push cart left, 1 = push cart right
        rwd += 1
        action = agent.get_action(obs)  # Random action for now - real agents will be smarter!

        # Take the action and see what happens
        next_obs, reward, terminated, truncated, info = env.step(action)

        # reward: +1 for each step the pole stays upright
        # terminated: True if pole falls too far (agent failed)
        # truncated: True if we hit the time limit (500 steps)

        agent.update(obs, action, reward, terminated, next_obs)

        obs = next_obs
        episode_over = terminated or truncated


    rwds.append(rwd)
    max_reward = max(rwd, max_reward)
    agent.decay_epsilon()



print(f"Max reward: {max_reward}")
print(f"Time elapsed: {(time.time() - start):.2f}")
env.close()
# Plotting the rewards over episodes
plt.plot(range(episodes), rwds)
plt.xlabel('Episodes')
plt.ylabel('Total Reward')
plt.title('Total Reward Over Time (Episodes)')
plt.show()
