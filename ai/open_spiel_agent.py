import numpy as np
from typing import Dict, List, Tuple, Any
import random

from ai.pacman_env import PacmanEnv


class GhostAgent:
    """Base class for ghost agents."""
    
    def __init__(self, ghost_type: str):
        """
        Initialize the agent.
        
        Args:
            ghost_type: The type of ghost to control
        """
        self.ghost_type = ghost_type
    
    def act(self, observation: Dict[str, np.ndarray]) -> int:
        """
        Choose an action based on the current observation.
        
        Args:
            observation: The current observation
            
        Returns:
            The action to take
        """
        raise NotImplementedError("Subclasses must implement this method")


class GhostEnvironmentWrapper:
    """
    Simple wrapper for the Gymnasium environment.
    """
    
    def __init__(self, env: PacmanEnv):
        """
        Initialize the wrapper.
        
        Args:
            env: The Gymnasium environment to wrap
        """
        self.env = env
        self.game_over = False
        self.total_reward = 0.0
        
    def reset(self) -> Dict:
        """Reset the environment."""
        obs, _ = self.env.reset()
        self.game_over = False
        self.total_reward = 0.0
        return obs
    
    def step(self, action: int) -> Tuple[Dict, float, bool]:
        """
        Take a step in the environment.
        
        Args:
            action: The action to take
            
        Returns:
            observation: The current observation
            reward: The reward for the action
            done: Whether the episode is done
        """
        obs, reward, terminated, truncated, _ = self.env.step(action)
        self.total_reward += reward
        self.game_over = terminated or truncated
        return obs, reward, self.game_over
    
    def get_legal_actions(self, obs: Dict) -> List[int]:
        """
        Get the legal actions for the current state.
        
        Args:
            obs: The current observation
            
        Returns:
            A list of legal actions
        """
        legal_moves = obs["legal_moves"]
        return [i for i, legal in enumerate(legal_moves) if legal]


class RandomGhostAgent(GhostAgent):
    """A ghost agent that takes random legal actions."""
    
    def act(self, observation: Dict[str, np.ndarray]) -> int:
        """Choose a random legal action."""
        legal_moves = observation["legal_moves"]
        legal_actions = [i for i, legal in enumerate(legal_moves) if legal]
        if not legal_actions:
            return 0  # Default to UP if no legal actions
        return random.choice(legal_actions)


class SmartGhostAgent(GhostAgent):
    """A ghost agent that uses simple heuristics for decision making."""
    
    def __init__(self, ghost_type: str, strategy: str = "chase", **strategy_params):
        """
        Initialize the agent.
        
        Args:
            ghost_type: The type of ghost to control
            strategy: The strategy to use ("chase", "random", "flee")
            strategy_params: Parameters for the strategy
        """
        super().__init__(ghost_type)
        self.strategy = strategy
        self.strategy_params = strategy_params
        self.env = None
        self.wrapper = None
        
    def initialize(self, env: PacmanEnv):
        """
        Initialize the agent with an environment.
        
        Args:
            env: The Gymnasium environment
        """
        self.env = env
        self.wrapper = GhostEnvironmentWrapper(env)
    
    def act(self, observation: Dict[str, np.ndarray]) -> int:
        """
        Choose an action based on the current strategy.
        
        Args:
            observation: The current observation
            
        Returns:
            The action to take
        """
        if self.env is None:
            # For simplicity, we'll allow acting without initialization
            # This makes it easier to use the agent in different contexts
            pass
        
        # Get legal actions
        legal_moves = observation["legal_moves"]
        legal_actions = [i for i, legal in enumerate(legal_moves) if legal]
        if not legal_actions:
            return 0  # Default to UP if no legal actions
        
        # Choose action based on strategy
        if self.strategy == "random":
            # Random strategy - choose a random legal action
            return random.choice(legal_actions)
        
        elif self.strategy == "chase":
            # Chase strategy - move towards Pac-Man
            ghost_pos = observation["ghost_position"]
            pacman_pos = observation["pacman_position"]
            
            # Calculate direction to Pac-Man
            dx = pacman_pos[0] - ghost_pos[0]
            dy = pacman_pos[1] - ghost_pos[1]
            
            # Determine best action based on direction
            best_action = None
            
            # Prioritize horizontal movement if dx is larger
            if abs(dx) > abs(dy):
                if dx > 0 and 1 in legal_actions:  # RIGHT
                    best_action = 1
                elif dx < 0 and 3 in legal_actions:  # LEFT
                    best_action = 3
                elif dy > 0 and 2 in legal_actions:  # DOWN
                    best_action = 2
                elif dy < 0 and 0 in legal_actions:  # UP
                    best_action = 0
            else:  # Prioritize vertical movement if dy is larger or equal
                if dy > 0 and 2 in legal_actions:  # DOWN
                    best_action = 2
                elif dy < 0 and 0 in legal_actions:  # UP
                    best_action = 0
                elif dx > 0 and 1 in legal_actions:  # RIGHT
                    best_action = 1
                elif dx < 0 and 3 in legal_actions:  # LEFT
                    best_action = 3
            
            # If no best action found, choose randomly
            if best_action is None:
                best_action = random.choice(legal_actions)
                
            return best_action
        
        elif self.strategy == "flee":
            # Flee strategy - move away from Pac-Man
            ghost_pos = observation["ghost_position"]
            pacman_pos = observation["pacman_position"]
            
            # Calculate direction away from Pac-Man
            dx = ghost_pos[0] - pacman_pos[0]
            dy = ghost_pos[1] - pacman_pos[1]
            
            # Determine best action based on direction
            best_action = None
            
            # Prioritize horizontal movement if dx is larger
            if abs(dx) > abs(dy):
                if dx > 0 and 1 in legal_actions:  # RIGHT
                    best_action = 1
                elif dx < 0 and 3 in legal_actions:  # LEFT
                    best_action = 3
                elif dy > 0 and 2 in legal_actions:  # DOWN
                    best_action = 2
                elif dy < 0 and 0 in legal_actions:  # UP
                    best_action = 0
            else:  # Prioritize vertical movement if dy is larger or equal
                if dy > 0 and 2 in legal_actions:  # DOWN
                    best_action = 2
                elif dy < 0 and 0 in legal_actions:  # UP
                    best_action = 0
                elif dx > 0 and 1 in legal_actions:  # RIGHT
                    best_action = 1
                elif dx < 0 and 3 in legal_actions:  # LEFT
                    best_action = 3
            
            # If no best action found, choose randomly
            if best_action is None:
                best_action = random.choice(legal_actions)
                
            return best_action
        
        else:
            # Default to random if strategy not recognized
            return random.choice(legal_actions)


def train_ghost_agent(env: PacmanEnv, agent: GhostAgent, num_episodes: int = 1000) -> GhostAgent:
    """
    Train a ghost agent using the environment.
    
    Args:
        env: The Gymnasium environment
        agent: The agent to train
        num_episodes: The number of episodes to train for
        
    Returns:
        The trained agent
    """
    if hasattr(agent, 'initialize'):
        agent.initialize(env)
    
    for episode in range(num_episodes):
        obs, _ = env.reset()
        done = False
        total_reward = 0
        
        while not done:
            action = agent.act(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward
        
        if episode % 10 == 0:
            print(f"Episode {episode}/{num_episodes}, Total Reward: {total_reward}")
    
    return agent


def save_agent(agent: GhostAgent, path: str):
    """
    Save the agent to a file.
    
    Args:
        agent: The agent to save
        path: The path to save to
    """
    # In a simplified implementation, we just save the agent type and strategy
    import json
    if hasattr(agent, 'strategy'):
        data = {
            'ghost_type': agent.ghost_type,
            'strategy': getattr(agent, 'strategy', 'random'),
            'strategy_params': getattr(agent, 'strategy_params', {})
        }
        with open(path, 'w') as f:
            json.dump(data, f)
        print(f"Agent saved to {path}")
    else:
        print(f"Agent does not support saving")


def load_agent(path: str, ghost_type: str) -> GhostAgent:
    """
    Load an agent from a file.
    
    Args:
        path: The path to load from
        ghost_type: The type of ghost
        
    Returns:
        The loaded agent
    """
    import json
    import os
    
    if os.path.exists(path):
        try:
            with open(path, 'r') as f:
                data = json.load(f)
            
            strategy = data.get('strategy', 'random')
            strategy_params = data.get('strategy_params', {})
            
            return SmartGhostAgent(ghost_type, strategy, **strategy_params)
        except Exception as e:
            print(f"Error loading agent: {e}")
    
    # Default to a random agent if loading fails
    return RandomGhostAgent(ghost_type)
