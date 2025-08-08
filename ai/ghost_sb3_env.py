import numpy as np
import pygame
from typing import Dict, Any, Tuple, Optional, List

import gymnasium as gym
from gymnasium import spaces

from model.board_definition import BoardDefinition
from model.level_config import LevelConfig
from levels.level_content_initializer import LevelContentInitializer
from model.board_structure import BoardStructure
from model.direction import Direction
from settings import *

from ai.player_policy import PlayerPolicy, RandomPlayerPolicy, PPOPlayerPolicy


class GhostSB3Env(gym.Env):
    """
    Gymnasium environment to train ONE ghost against a policy-driven Pac-Man.

    Actions: 0=UP, 1=RIGHT, 2=DOWN, 3=LEFT

    Observation (Dict):
      - ghost_position: (x, y)
      - pacman_position: (x, y)
      - legal_moves: [up, right, down, left]
      - local_board: flattened 7x7 around ghost

    Pac-Man is controlled each step by a provided PlayerPolicy
    (random or PPO-loaded).
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": FPS}

    def __init__(self, ghost_type: str, pacman_policy: PlayerPolicy, render_mode: Optional[str] = None, max_steps: int = 4000):
        super().__init__()
        self.ghost_type = ghost_type.lower()
        self.pacman_policy = pacman_policy
        self.render_mode = render_mode
        self.max_steps = max_steps

        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Dict({
            "ghost_position": spaces.Box(low=0, high=np.inf, shape=(2,), dtype=np.float32),
            "pacman_position": spaces.Box(low=0, high=np.inf, shape=(2,), dtype=np.float32),
            "legal_moves": spaces.MultiBinary(4),
            "local_board": spaces.Box(low=0, high=9, shape=(49,), dtype=np.int8),
        })

        pygame.init()
        if self.render_mode == "human":
            self.screen = pygame.display.set_mode(RESOLUTION)
        else:
            try:
                self.screen = pygame.display.set_mode(RESOLUTION, flags=pygame.HIDDEN)
            except Exception:
                self.screen = pygame.display.set_mode(RESOLUTION)

        self.game_engine = None
        self.board = None
        self.board_width = None
        self.board_height = None
        self.tile_width = None
        self.tile_height = None
        self.player = None
        self.ghosts: List[Any] = []
        self.ghost = None

        self._steps = 0
        self._prev_score = 0
        self._init_game()

    def _init_game(self):
        board_copy = BOARD.copy()
        board_definition = BoardDefinition(board_copy)
        level_1 = LevelConfig(wall_color='blue', gate_color='white',
                              board_definition=board_definition, power_up_limit=POWER_UP_LIMIT)
        level_init = LevelContentInitializer(level_1, self.screen)
        self.game_engine = level_init.init_game_engine()

        self.board = self.game_engine.board
        self.board_width = self.game_engine.board_width
        self.board_height = self.game_engine.board_height
        self.tile_width = self.game_engine.tile_width
        self.tile_height = self.game_engine.tile_height
        self.player = self.game_engine.player
        self.ghosts = self.game_engine.ghosts

        # Find the training ghost by class name
        target = None
        for g in self.ghosts:
            if g.__class__.__name__.lower() == self.ghost_type:
                target = g
                break
        if target is None:
            # Fallback: first ghost
            target = self.ghosts[0]
        self.ghost = target

        # Ensure entities are in active chase mode
        self.player.set_to_chase()
        for g in self.ghosts:
            g.set_to_chase()

        self._prev_score = self.game_engine.level.score
        self._steps = 0

    # ---------- Observation helpers ----------
    def _ghost_obs(self) -> Dict[str, np.ndarray]:
        gx, gy = self.ghost.location_x, self.ghost.location_y
        px, py = self.player.location_x, self.player.location_y

        # Legal moves for the ghost (based on its current turns booleans)
        legal = np.array([
            int(self.ghost.turns.up),
            int(self.ghost.turns.right),
            int(self.ghost.turns.down),
            int(self.ghost.turns.left),
        ], dtype=np.int8)

        # Local board around ghost
        tx = gx // self.tile_width
        ty = gy // self.tile_height
        local = np.zeros(49, dtype=np.int8)
        idx = 0
        for y in range(ty - 3, ty + 4):
            for x in range(tx - 3, tx + 4):
                if 0 <= y < self.board_height and 0 <= x < self.board_width:
                    local[idx] = self.board[y][x]
                else:
                    local[idx] = BoardStructure.VERTICAL_WALL.value
                idx += 1

        return {
            "ghost_position": np.array([gx, gy], dtype=np.float32),
            "pacman_position": np.array([px, py], dtype=np.float32),
            "legal_moves": legal,
            "local_board": local,
        }

    def _player_obs(self) -> Dict[str, np.ndarray]:
        # Observation format compatible with PacmanPlayerEnv
        ppos = np.array([self.player.location_x, self.player.location_y], dtype=np.float32)
        gpos = []
        for g in self.ghosts:
            gpos.extend([g.location_x, g.location_y])
        gpos = np.array(gpos, dtype=np.float32)

        # Derive legal moves for player
        try:
            self.player._check_borders_ahead()  # refresh turn flags
        except Exception:
            pass
        legal = np.array([
            int(self.player.turns.up),
            int(self.player.turns.right),
            int(self.player.turns.down),
            int(self.player.turns.left),
        ], dtype=np.int8)

        # Local board around player
        px_tile = self.player.location_x // self.tile_width
        py_tile = self.player.location_y // self.tile_height
        local = np.zeros(49, dtype=np.int8)
        idx = 0
        for y in range(py_tile - 3, py_tile + 4):
            for x in range(px_tile - 3, px_tile + 4):
                if 0 <= y < self.board_height and 0 <= x < self.board_width:
                    local[idx] = self.board[y][x]
                else:
                    local[idx] = BoardStructure.VERTICAL_WALL.value
                idx += 1

        powerup = np.array([1 if self.player.powerup else 0], dtype=np.int8)
        return {
            "player_position": ppos,
            "ghost_positions": gpos,
            "legal_moves": legal,
            "local_board": local,
            "powerup": powerup,
        }

    # ---------- Gym API ----------
    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        super().reset(seed=seed)
        self._init_game()
        obs = self._ghost_obs()
        info = {"score": self.game_engine.level.score}
        return obs, info

    def step(self, action: int) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        # 1) Pac-Man policy picks action and we move player via engine function
        p_action = self.pacman_policy.act(self._player_obs())
        p_dir = {0: Direction.UP, 1: Direction.RIGHT, 2: Direction.DOWN, 3: Direction.LEFT}[int(p_action)]
        self.game_engine.direction_command = p_dir
        self.game_engine.move_player()

        # 2) Apply ghost action to training ghost directly
        g_dir = {0: Direction.UP, 1: Direction.RIGHT, 2: Direction.DOWN, 3: Direction.LEFT}[int(action)]
        self.ghost._move(g_dir)

        # 3) Move other ghosts using their built-in behavior
        for g in self.ghosts:
            if g is self.ghost:
                continue
            g.follow_target()

        # 4) Resolve collisions
        prev_state = self.ghost.state
        prev_distance = np.hypot(self.ghost.location_x - self.player.location_x,
                                 self.ghost.location_y - self.player.location_y)
        prev_score = self.game_engine.level.score

        self.game_engine.check_ghosts_and_player_collision()

        # Reward shaping similar to PacmanEnv
        reward = 0.0
        curr_distance = np.hypot(self.ghost.location_x - self.player.location_x,
                                 self.ghost.location_y - self.player.location_y)
        if self.ghost.is_frightened():
            reward += (curr_distance - prev_distance) * 0.1
        elif self.ghost.is_chasing() or self.ghost.is_scatter():
            reward += (prev_distance - curr_distance) * 0.1

        # Penalty if this ghost got eaten
        if prev_state != self.ghost.State.EATEN and self.ghost.is_eaten():
            reward -= 10.0

        # Bonus if player got eaten and this ghost was in CHASE
        if self.player.is_eaten() and prev_state == self.ghost.State.CHASE:
            reward += 20.0

        # Episode termination
        terminated = bool(self.game_engine.game_over)
        truncated = False

        self._steps += 1
        if self._steps >= self.max_steps:
            truncated = True

        obs = self._ghost_obs()
        info = {"score": self.game_engine.level.score,
                "score_delta": self.game_engine.level.score - prev_score}
        return obs, float(reward), terminated, truncated, info

    def render(self):
        if self.render_mode == "rgb_array" and self.game_engine is not None:
            return pygame.surfarray.array3d(self.game_engine.screen)
        return None

    def close(self):
        try:
            pygame.quit()
        except Exception:
            pass
