import argparse
import os
import sys
from typing import Optional, Dict

import numpy as np
import pygame

# Ensure project root on path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from model.board_definition import BoardDefinition
from model.level_config import LevelConfig
from levels.level_content_initializer import LevelContentInitializer
from draw.game_engine import GameEngine
from model.direction import Direction
from model.entity.ghost.blinky import Blinky
from settings import *

from ai.player_policy import RandomPlayerPolicy, PPOPlayerPolicy


class PPOGhostPolicy:
    """Adapter to use a Stable‑Baselines3 PPO ghost model with .predict on dict obs."""
    def __init__(self, model_path: str):
        from stable_baselines3 import PPO  # lazy import
        self.model = PPO.load(model_path)

    def act(self, observation: Dict[str, np.ndarray]) -> int:
        action, _ = self.model.predict(observation, deterministic=True)
        return int(action)


def ghost_observation(game: GameEngine, ghost) -> Dict[str, np.ndarray]:
    # Ghost obs format used during training in GhostSB3Env
    gx, gy = ghost.location_x, ghost.location_y
    px, py = game.player.location_x, game.player.location_y

    # Ensure turns are up to date
    try:
        ghost._check_borders_ahead()
    except Exception:
        pass

    legal = np.array([
        int(ghost.turns.up),
        int(ghost.turns.right),
        int(ghost.turns.down),
        int(ghost.turns.left),
    ], dtype=np.int8)

    tx = gx // game.tile_width
    ty = gy // game.tile_height
    local = np.zeros(49, dtype=np.int8)
    idx = 0
    for y in range(ty - 3, ty + 4):
        for x in range(tx - 3, tx + 4):
            if 0 <= y < game.board_height and 0 <= x < game.board_width:
                local[idx] = game.board[y][x]
            else:
                local[idx] = 1  # vertical wall value
            idx += 1

    return {
        "ghost_position": np.array([gx, gy], dtype=np.float32),
        "pacman_position": np.array([px, py], dtype=np.float32),
        "legal_moves": legal,
        "local_board": local,
    }


def player_observation(game: GameEngine) -> Dict[str, np.ndarray]:
    # Observation compatible with PacmanPlayerEnv
    ppos = np.array([game.player.location_x, game.player.location_y], dtype=np.float32)
    gpos = []
    for g in game.ghosts:
        gpos.extend([g.location_x, g.location_y])
    gpos = np.array(gpos, dtype=np.float32)

    try:
        game.player._check_borders_ahead()
    except Exception:
        pass
    legal = np.array([
        int(game.player.turns.up),
        int(game.player.turns.right),
        int(game.player.turns.down),
        int(game.player.turns.left),
    ], dtype=np.int8)

    px_tile = game.player.location_x // game.tile_width
    py_tile = game.player.location_y // game.tile_height
    local = np.zeros(49, dtype=np.int8)
    idx = 0
    for y in range(py_tile - 3, py_tile + 4):
        for x in range(px_tile - 3, px_tile + 4):
            if 0 <= y < game.board_height and 0 <= x < game.board_width:
                local[idx] = game.board[y][x]
            else:
                local[idx] = 1
            idx += 1

    powerup = np.array([1 if game.player.powerup else 0], dtype=np.int8)
    return {
        "player_position": ppos,
        "ghost_positions": gpos,
        "legal_moves": legal,
        "local_board": local,
        "powerup": powerup,
    }


def parse_args():
    p = argparse.ArgumentParser(description="Play match: PPO Pac-Man vs PPO Blinky (others default)")
    p.add_argument("--pacman_model", type=str, default="", help="Path to Pac-Man PPO .zip; empty => random")
    p.add_argument("--blinky_model", type=str, required=True, help="Path to Blinky PPO .zip")
    p.add_argument("--max_steps", type=int, default=10000)
    return p.parse_args()


def main():
    args = parse_args()

    pygame.init()
    screen = pygame.display.set_mode(RESOLUTION)
    pygame.display.set_caption("Pac-Man: PPO Pac-Man vs PPO Blinky")
    clock = pygame.time.Clock()

    board_copy = BOARD.copy()
    board_definition = BoardDefinition(board_copy)
    level = LevelConfig(wall_color='blue', gate_color='white', board_definition=board_definition, power_up_limit=POWER_UP_LIMIT)
    init = LevelContentInitializer(level, screen)
    game: GameEngine = init.init_game_engine()

    # Set all to chase to skip READY sequence
    game.player.set_to_chase()
    for g in game.ghosts:
        g.set_to_chase()

    # Policies
    pacman_policy = PPOPlayerPolicy(args.pacman_model) if args.pacman_model else RandomPlayerPolicy()
    blinky_policy = PPOGhostPolicy(args.blinky_model)

    # Find blinky reference
    blinky = None
    for g in game.ghosts:
        if isinstance(g, Blinky):
            blinky = g
            break
    if blinky is None:
        blinky = game.ghosts[0]

    running = True
    step = 0

    while running and not game.game_over and step < args.max_steps:
        # Handle quit
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        # Decide Pac-Man move
        p_obs = player_observation(game)
        p_action = pacman_policy.act(p_obs)
        p_dir = {0: Direction.UP, 1: Direction.RIGHT, 2: Direction.DOWN, 3: Direction.LEFT}[int(p_action)]

        # Apply Pac-Man move
        game.direction_command = p_dir
        game.move_player()

        # Ghosts: Blinky via PPO, others default behavior
        g_obs = ghost_observation(game, blinky)
        g_action = blinky_policy.act(g_obs)
        g_dir = {0: Direction.UP, 1: Direction.RIGHT, 2: Direction.DOWN, 3: Direction.LEFT}[int(g_action)]
        blinky._move(g_dir)

        for g in game.ghosts:
            if g is blinky:
                continue
            g.follow_target()

        # Collisions
        game.check_ghosts_and_player_collision()

        # Now clear and draw updated frame (this removes the pre-move blit from Player.move)
        game.screen.fill((0, 0, 0))
        game.render_level()
        game.render_ghosts()
        game.render_player()
        game.draw_misc()

        pygame.display.flip()
        clock.tick(FPS)
        step += 1

    # Final screen or exit
    if game.game_over:
        game.show_game_over()
        pygame.display.flip()
        pygame.time.wait(2000)

    pygame.quit()


if __name__ == "__main__":
    main()
