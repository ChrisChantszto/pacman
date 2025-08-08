import numpy as np
import pygame
from typing import Dict, Any, Tuple, Optional

import gymnasium as gym
from gymnasium import spaces

from model.board_definition import BoardDefinition
from model.level_config import LevelConfig
from levels.level_content_initializer import LevelContentInitializer
from model.board_structure import BoardStructure
from model.direction import Direction
from settings import *


class PacmanPlayerEnv(gym.Env):
    """
    Gymnasium environment to train the Pac-Man player.

    Actions: 0=UP, 1=RIGHT, 2=DOWN, 3=LEFT
    Observation:
      - player_position: (x, y) in pixels
      - ghost_positions: (blinky_x, blinky_y, pinky_x, pinky_y, inky_x, inky_y, clyde_x, clyde_y)
      - legal_moves: [up, right, down, left] (0/1)
      - local_board: flattened 7x7 grid around player, ints from BoardStructure
      - powerup: 1 if power-up active else 0
    Reward shaping:
      - +score_delta (10 for dot, 50 for big dot, ghost/eat scores) scaled by 1.0
      - -200 on death (when player becomes EATEN)
      - +0.1 living reward per step
    Episode ends when:
      - player becomes EATEN (one life lost)
      - or all dots are eaten
      - or max_steps per episode reached
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": FPS}

    def __init__(self, render_mode: Optional[str] = None, max_steps: int = 4000):
        super().__init__()
        self.render_mode = render_mode
        self.max_steps = max_steps

        # Action space: 4 directions
        self.action_space = spaces.Discrete(4)

        # Observation space
        self.observation_space = spaces.Dict({
            "player_position": spaces.Box(low=0, high=np.inf, shape=(2,), dtype=np.float32),
            "ghost_positions": spaces.Box(low=0, high=np.inf, shape=(8,), dtype=np.float32),
            "legal_moves": spaces.MultiBinary(4),
            "local_board": spaces.Box(low=0, high=9, shape=(49,), dtype=np.int8),
            "powerup": spaces.MultiBinary(1)
        })

        # Runtime state
        self.screen: Optional[pygame.Surface] = None
        self.game_engine = None
        self.board = None
        self.board_width = None
        self.board_height = None
        self.tile_width = None
        self.tile_height = None
        self.player = None
        self.ghosts = None

        self._steps = 0
        self._prev_score = 0

        # Initialize Pygame surface (hidden if not human)
        pygame.init()
        if self.render_mode == "human":
            self.screen = pygame.display.set_mode(RESOLUTION)
        else:
            # Create a hidden window to compute tile metrics
            try:
                self.screen = pygame.display.set_mode(RESOLUTION, flags=pygame.HIDDEN)
            except Exception:
                # Fallback if HIDDEN not supported
                self.screen = pygame.display.set_mode(RESOLUTION)

        self._init_game()

    def _init_game(self):
        board_copy = BOARD.copy()
        board_definition = BoardDefinition(board_copy)
        level_1 = LevelConfig(wall_color='blue', gate_color='white',
                              board_definition=board_definition, power_up_limit=POWER_UP_LIMIT)
        level_init = LevelContentInitializer(level_1, self.screen)
        self.game_engine = level_init.init_game_engine()

        # Shortcuts
        self.board = self.game_engine.board
        self.board_width = self.game_engine.board_width
        self.board_height = self.game_engine.board_height
        self.tile_width = self.game_engine.tile_width
        self.tile_height = self.game_engine.tile_height
        self.player = self.game_engine.player
        self.ghosts = self.game_engine.ghosts

        # Ensure starting state allows movement
        self.player.set_to_chase()
        for g in self.ghosts:
            g.set_to_chase()

        self._prev_score = self.game_engine.level.score
        self._steps = 0

    def _compute_local_board(self, center_x: int, center_y: int) -> np.ndarray:
        px_tile = center_x // self.tile_width
        py_tile = center_y // self.tile_height
        local = np.zeros(49, dtype=np.int8)
        idx = 0
        for y in range(py_tile - 3, py_tile + 4):
            for x in range(px_tile - 3, px_tile + 4):
                if 0 <= y < self.board_height and 0 <= x < self.board_width:
                    local[idx] = self.board[y][x]
                else:
                    local[idx] = BoardStructure.VERTICAL_WALL.value
                idx += 1
        return local

    def _legal_moves(self) -> np.ndarray:
        # Update possible turns based on current surroundings
        # We call the player's internal border check to refresh legal flags
        try:
            self.player._check_borders_ahead()  # type: ignore[attr-defined]
        except Exception:
            pass
        return np.array([
            int(self.player.turns.up),
            int(self.player.turns.right),
            int(self.player.turns.down),
            int(self.player.turns.left),
        ], dtype=np.int8)

    def _get_obs(self) -> Dict[str, np.ndarray]:
        ppos = np.array([self.player.location_x, self.player.location_y], dtype=np.float32)
        gpos = []
        for g in self.ghosts:
            gpos.extend([g.location_x, g.location_y])
        gpos = np.array(gpos, dtype=np.float32)
        legal = self._legal_moves()
        local = self._compute_local_board(self.player.location_x, self.player.location_y)
        powerup = np.array([1 if self.player.powerup else 0], dtype=np.int8)
        return {
            "player_position": ppos,
            "ghost_positions": gpos,
            "legal_moves": legal,
            "local_board": local,
            "powerup": powerup
        }

    def _get_info(self) -> Dict[str, Any]:
        # Remaining dots
        dots_left = 0
        for row in self.board:
            for cell in row:
                if cell == BoardStructure.DOT.value or cell == BoardStructure.BIG_DOT.value:
                    dots_left += 1
        return {
            "score": self.game_engine.level.score,
            "lives": self.player.lives,
            "dots_left": dots_left
        }

    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        super().reset(seed=seed)
        # Re-init a fresh game for each episode to simplify state reset
        self._init_game()
        observation = self._get_obs()
        info = self._get_info()
        return observation, info

    def step(self, action: int) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        # Map action to Direction
        direction = {
            0: Direction.UP,
            1: Direction.RIGHT,
            2: Direction.DOWN,
            3: Direction.LEFT,
        }[int(action)]

        prev_score = self.game_engine.level.score
        prev_lives = self.player.lives

        # Drive the simulation a small chunk: move player once, move ghosts once, resolve collisions
        self.game_engine.direction_command = direction
        # Move player (includes dot eating and powerup logic)
        self.game_engine.move_player()
        # Move ghosts based on their AI
        self.game_engine.move_ghosts()
        # Check collisions after movements
        self.game_engine.check_ghosts_and_player_collision()

        # Reward shaping
        reward = 0.0
        score_delta = float(self.game_engine.level.score - prev_score)
        reward += score_delta  # preserve original game rewards
        reward += 0.1  # small living reward

        terminated = False
        truncated = False

        # End episode on death
        if self.player.is_eaten() or self.player.lives < prev_lives:
            reward -= 200.0
            terminated = True

        # End episode if all dots eaten
        info = self._get_info()
        if info["dots_left"] == 0:
            reward += 500.0
            terminated = True

        self._steps += 1
        if self._steps >= self.max_steps:
            truncated = True

        observation = self._get_obs()
        return observation, float(reward), bool(terminated), bool(truncated), info

    def render(self):
        if self.render_mode == "rgb_array" and self.game_engine is not None:
            return pygame.surfarray.array3d(self.game_engine.screen)
        # human mode handled externally by the game loop if needed
        return None

    def close(self):
        try:
            pygame.quit()
        except Exception:
            pass
