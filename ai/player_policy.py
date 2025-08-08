from typing import Dict, Any, Optional
import numpy as np

from model.direction import Direction


class PlayerPolicy:
    """Abstract player policy that outputs an action 0..3 (UP, RIGHT, DOWN, LEFT)."""

    def act(self, observation: Dict[str, np.ndarray]) -> int:
        raise NotImplementedError


class RandomPlayerPolicy(PlayerPolicy):
    def act(self, observation: Dict[str, np.ndarray]) -> int:
        legal = observation.get("legal_moves")
        if legal is None:
            return 0
        legal_actions = [i for i, ok in enumerate(legal) if ok]
        if not legal_actions:
            return 0
        return int(np.random.choice(legal_actions))


class PPOPlayerPolicy(PlayerPolicy):
    def __init__(self, model_path: str):
        from stable_baselines3 import PPO  # lazy import
        self.model = PPO.load(model_path)

    def act(self, observation: Dict[str, np.ndarray]) -> int:
        # Stable-Baselines3 PPO MultiInputPolicy supports dict observations directly
        action, _ = self.model.predict(observation, deterministic=True)
        return int(action)
