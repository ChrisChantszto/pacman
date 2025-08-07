import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
from typing import Optional, Dict, Any, Tuple

from model.board_structure import BoardStructure
from model.direction import Direction
from model.entity.ghost.ghost import Ghost
from model.entity.player.player import Player
from settings import *


class PacmanEnv(gym.Env):
    """
    Gymnasium environment for Pac-Man ghost training.
    This environment allows training AI agents to control ghosts in the Pac-Man game.
    """
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": FPS}

    def __init__(self, ghost_type: str, game_engine=None, render_mode: Optional[str] = None):
        """
        Initialize the Pac-Man environment for a specific ghost type.
        
        Args:
            ghost_type: The type of ghost to train ("blinky", "pinky", "inky", "clyde")
            game_engine: Reference to the game engine
            render_mode: The render mode ("human" or "rgb_array")
        """
        self.ghost_type = ghost_type
        self.game_engine = game_engine
        self.render_mode = render_mode
        
        # Define action and observation spaces
        # Actions: UP, RIGHT, DOWN, LEFT
        self.action_space = spaces.Discrete(4)
        
        # Observation space: 
        # - Ghost position (x, y)
        # - Pacman position (x, y)
        # - Legal moves (up, right, down, left)
        # - Board state around ghost (flattened 7x7 grid)
        self.observation_space = spaces.Dict({
            "ghost_position": spaces.Box(low=0, high=np.inf, shape=(2,), dtype=np.float32),
            "pacman_position": spaces.Box(low=0, high=np.inf, shape=(2,), dtype=np.float32),
            "legal_moves": spaces.MultiBinary(4),
            "local_board": spaces.Box(low=0, high=9, shape=(49,), dtype=np.int8)
        })
        
        self.ghost = None
        self.player = None
        self.board = None
        self.board_width = None
        self.board_height = None
        self.tile_width = None
        self.tile_height = None
        
        # For rendering
        self.screen = None
        self.clock = None
        
    def _get_obs(self) -> Dict[str, np.ndarray]:
        """Get the current observation."""
        if not self.ghost or not self.player:
            raise ValueError("Environment not initialized. Call reset() first.")
        
        # Get ghost position
        ghost_x, ghost_y = self.ghost.location_x, self.ghost.location_y
        ghost_pos = np.array([ghost_x, ghost_y], dtype=np.float32)
        
        # Get pacman position
        pacman_x, pacman_y = self.player.location_x, self.player.location_y
        pacman_pos = np.array([pacman_x, pacman_y], dtype=np.float32)
        
        # Get legal moves
        legal_moves = np.array([
            self.ghost.turns.up,
            self.ghost.turns.right,
            self.ghost.turns.down,
            self.ghost.turns.left
        ], dtype=np.int8)
        
        # Get local board state (7x7 grid centered on ghost)
        ghost_tile_x = ghost_x // self.tile_width
        ghost_tile_y = ghost_y // self.tile_height
        
        local_board = np.zeros(49, dtype=np.int8)
        idx = 0
        for y in range(ghost_tile_y - 3, ghost_tile_y + 4):
            for x in range(ghost_tile_x - 3, ghost_tile_x + 4):
                if 0 <= y < self.board_height and 0 <= x < self.board_width:
                    local_board[idx] = self.board[y][x]
                else:
                    # Out of bounds is treated as a wall
                    local_board[idx] = BoardStructure.VERTICAL_WALL.value
                idx += 1
        
        return {
            "ghost_position": ghost_pos,
            "pacman_position": pacman_pos,
            "legal_moves": legal_moves,
            "local_board": local_board
        }
    
    def _get_info(self) -> Dict[str, Any]:
        """Get additional information."""
        if not self.ghost or not self.player:
            raise ValueError("Environment not initialized. Call reset() first.")
            
        # Calculate distance to pacman
        ghost_x, ghost_y = self.ghost.location_x, self.ghost.location_y
        pacman_x, pacman_y = self.player.location_x, self.player.location_y
        distance = np.sqrt((ghost_x - pacman_x)**2 + (ghost_y - pacman_y)**2)
        
        return {
            "distance_to_pacman": distance,
            "ghost_state": self.ghost.state.name,
            "pacman_powerup": self.player.powerup,
            "score": self.game_engine.level.score if self.game_engine else 0
        }
    
    def reset(self, seed=None, options=None) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """Reset the environment to initial state."""
        super().reset(seed=seed)
        
        if self.game_engine:
            # Get references to game objects
            self.board = self.game_engine.board
            self.board_width = self.game_engine.board_width
            self.board_height = self.game_engine.board_height
            self.tile_width = self.game_engine.tile_width
            self.tile_height = self.game_engine.tile_height
            self.player = self.game_engine.player
            
            # Find the correct ghost
            for ghost in self.game_engine.ghosts:
                ghost_class_name = ghost.__class__.__name__.lower()
                if ghost_class_name == self.ghost_type.lower():
                    self.ghost = ghost
                    break
            
            if not self.ghost:
                raise ValueError(f"Ghost type '{self.ghost_type}' not found in game engine")
        else:
            raise ValueError("Game engine not provided")
        
        # Reset ghost position
        self.ghost.reset_position()
        
        observation = self._get_obs()
        info = self._get_info()
        
        return observation, info
    
    def step(self, action: int) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        """
        Take a step in the environment.
        
        Args:
            action: The action to take (0: UP, 1: RIGHT, 2: DOWN, 3: LEFT)
            
        Returns:
            observation: The current observation
            reward: The reward for the action
            terminated: Whether the episode is terminated
            truncated: Whether the episode is truncated
            info: Additional information
        """
        if not self.ghost or not self.player:
            raise ValueError("Environment not initialized. Call reset() first.")
        
        # Convert action to Direction
        direction_map = {
            0: Direction.UP,
            1: Direction.RIGHT,
            2: Direction.DOWN,
            3: Direction.LEFT
        }
        direction = direction_map[action]
        
        # Store previous state for reward calculation
        prev_distance = np.sqrt(
            (self.ghost.location_x - self.player.location_x)**2 + 
            (self.ghost.location_y - self.player.location_y)**2
        )
        prev_state = self.ghost.state
        
        # Apply action
        self.ghost._move(direction)
        
        # Calculate reward
        reward = 0
        
        # Current distance to pacman
        curr_distance = np.sqrt(
            (self.ghost.location_x - self.player.location_x)**2 + 
            (self.ghost.location_y - self.player.location_y)**2
        )
        
        # Reward based on ghost state and distance to pacman
        if self.ghost.is_frightened():
            # When frightened, reward for moving away from pacman
            reward += (curr_distance - prev_distance) * 0.1
        elif self.ghost.is_chasing() or self.ghost.is_scatter():
            # When chasing, reward for moving closer to pacman
            reward += (prev_distance - curr_distance) * 0.1
        
        # Penalty for being eaten
        if prev_state != self.ghost.State.EATEN and self.ghost.is_eaten():
            reward -= 10
        
        # Reward for eating pacman
        if self.player.is_eaten() and prev_state == self.ghost.State.CHASE:
            reward += 20
        
        # Check if episode is done
        terminated = self.game_engine.game_over if self.game_engine else False
        truncated = False
        
        observation = self._get_obs()
        info = self._get_info()
        
        return observation, reward, terminated, truncated, info
    
    def render(self):
        """Render the environment."""
        if self.render_mode == "rgb_array":
            return pygame.surfarray.array3d(self.game_engine.screen) if self.game_engine else None
        
        # The game engine handles rendering in "human" mode
        return None
    
    def close(self):
        """Close the environment."""
        if self.screen is not None:
            pygame.quit()
