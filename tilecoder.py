import numpy as np
import random
import gym
from collections import defaultdict

# Tile Coding Class
class TileCoder:
    def __init__(self, num_tilings, num_tiles, state_range, action_range):
        self.num_tilings = num_tilings
        self.num_tiles = num_tiles
        self.state_range = state_range
        self.action_range = action_range
        self.num_state_bins = len(state_range)
        self.num_action_bins = len(action_range)
        
        # Set up tile grid parameters for each tiling
        self.tile_width_state = [(state_range[i][1] - state_range[i][0]) / num_tiles for i in range(self.num_state_bins)]
        self.tile_width_action = (action_range[1] - action_range[0]) / num_tiles
        
        # Dictionary to store Q-values for active tiles
        self.q_values = defaultdict(float)

    def get_tiles(self, state, action):
        """
        Given a state-action pair, return the active tiles across all tilings.
        """
        state_indices = []
        action_index = int((action - self.action_range[0]) / self.tile_width_action)

        # Get state indices for each tiling
        for t in range(self.num_tilings):
            # Offset for tiling (staggering the tilings)
            offset = [t * self.tile_width_state[i] / self.num_tilings for i in range(self.num_state_bins)]
            state_tile_indices = []
            for i in range(self.num_state_bins):
                # Discretize the state within the current tile
                tile_index = int((state[i] - self.state_range[i][0] + offset[i]) / self.tile_width_state[i])
                state_tile_indices.append(tile_index)
            state_indices.append(tuple(state_tile_indices + [action_index]))
        
        return state_indices

    def get_q_value(self, state, action):
        """
        Given a state-action pair, return the Q-value.
        """
        tiles = self.get_tiles(state, action)
        return sum(self.q_values[tuple(tile)] for tile in tiles)

    def update_q_value(self, state, action, target, alpha=0.1):
        """
        Update Q-values for active tiles given a target value.
        """
        tiles = self.get_tiles(state, action)
        for tile in tiles:
            self.q_values[tuple(tile)] += alpha * (target - self.q_values[tuple(tile)])
