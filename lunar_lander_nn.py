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
import os
from cart import SimpleNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class LLAgent:
    def __init__(
        self,
        env: gym.Env,
        learning_rate: float,
        initial_epsilon: float,
        epsilon_decay: float,
        final_epsilon: float,
        memory_size: int,
        memory_reset: int,
        discount_factor: float = 0.95,

    ):
        self.env = env

        input_size = env.observation_space.shape[0]
        num_actions = env.action_space.n

        self.policy_model = SimpleNN(input_size, num_actions).to(device)
        self.target_model = SimpleNN(input_size, num_actions).to(device)
        self.target_model.load_state_dict(self.policy_model.state_dict())


        self.lr = learning_rate
        self.discount_factor = discount_factor  # How much we care about future rewards

        # Exploration parameters
        self.epsilon = initial_epsilon
        self.epsilon_decay = epsilon_decay
        self.final_epsilon = final_epsilon
        self.optimizer = optim.AdamW(self.policy_model.parameters(), lr=self.lr, amsgrad=True)

        self.mem_size = memory_size
        self.mem_rst = memory_reset
        self.step = 0

        self.memory = []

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
            state_tensor = torch.FloatTensor(obs).unsqueeze(0)
            action = self.policy_model(state_tensor)
            return action.argmax().item()
        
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

        self.memory.append((obs, action, reward, next_obs, terminated))

        if len(self.memory) < self.mem_size:
            return
        
        batch = random.sample(self.memory, self.mem_size)
        state_batch, action_batch, reward_batch, next_state_batch, done_batch = zip(*batch)

        state_batch = torch.FloatTensor(np.array(state_batch)).to(device)
        action_batch = torch.LongTensor(action_batch).unsqueeze(1).to(device)
        reward_batch = torch.FloatTensor(reward_batch).to(device)
        next_state_batch = torch.FloatTensor(np.array(next_state_batch)).to(device)
        done_batch = torch.FloatTensor(done_batch).to(device)

        q_values = self.policy_model(state_batch).gather(1, action_batch).squeeze()

        with torch.no_grad():
            max_next_q_values = self.target_model(next_state_batch).max(1)[0]
            target_q_values = reward_batch + self.discount_factor * max_next_q_values * (1 - done_batch)

        # Calculate loss and perform backward pass
        criterion = nn.MSELoss()
        loss = criterion(q_values, target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.step += 1
        if self.step % self.mem_rst == 0:
            self.target_model.load_state_dict(self.policy_model.state_dict())


    def decay_epsilon(self):
        """Reduce exploration rate after each episode."""
        self.epsilon = max(self.final_epsilon, self.epsilon - self.epsilon_decay)

    def save_model(self, path):
        torch.save(self.policy_model.state_dict(), path)


# Create our training environment - a cart with a pole that needs balancing
env = gym.make("LunarLander-v3", continuous=False, gravity=-10.0,

               enable_wind=False, wind_power=15.0, turbulence_power=1.5)

episodes = 600

rwds = []

agent = LLAgent(
    env=env,
    learning_rate=0.005,
    initial_epsilon=1.0,
    epsilon_decay=1/(episodes / 2),
    final_epsilon=0.01,
    memory_size = 128,
    memory_reset = 1000,
    discount_factor=0.99
)

max_reward = 0

start = time.time()
for i in tqdm(range(episodes)):
    # if i == episodes - 1:
    #     env = gym.make("MountainCar-v0", render_mode='human')
        
    obs, info = env.reset()
    episode_over = False
    rwd = 0


    while not episode_over:
        # Choose an action: 0 = push cart left, 1 = push cart right
        action = agent.get_action(obs)

        # Take the action and see what happens
        next_obs, reward, terminated, truncated, info = env.step(action)

        # terminated: True if pole falls too far (agent failed)
        # truncated: True if we hit the time limit (500 steps)

        agent.update(obs, action, reward, terminated, next_obs)

        obs = next_obs
        episode_over = terminated or truncated

        rwd = reward

    rwds.append(rwd)
    max_reward = max(rwd, max_reward)
    agent.decay_epsilon()

# Save model to this path
agent.save_model("lunarlander2.pt")

print(f"Max reward: {max_reward}   Average reward: {sum(rwds)/len(rwds)}")
print(f"Time elapsed: {(time.time() - start):.2f}")
env.close()
# Plotting the rewards over episodes
plt.plot(range(episodes), rwds)
plt.xlabel('Episodes')
plt.ylabel('Total Reward')
plt.title('Total Reward Over Time (Episodes)')
plt.show()
