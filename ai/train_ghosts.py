import argparse
import os
import time
import numpy as np
import pygame
import sys
from typing import List, Dict, Any

# Add the parent directory to the path so we can import modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ai.pacman_env import PacmanEnv
from ai.open_spiel_agent import SmartGhostAgent, RandomGhostAgent, GhostAgent, train_ghost_agent, save_agent
from model.entity.ghost.ai_ghost import AIBlinky, AIPinky, AIInky, AIClyde
from draw.game_engine import GameEngine
from model.board_definition import BoardDefinition
from model.level_config import LevelConfig
from levels.level_content_initializer import LevelContentInitializer
from settings import *


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train ghost agents for Pac-Man')
    parser.add_argument('--ghost', type=str, choices=['blinky', 'pinky', 'inky', 'clyde', 'all'], 
                        default='all', help='Ghost to train')
    parser.add_argument('--strategy', type=str, choices=['chase', 'random', 'flee'], 
                        default='chase', help='Strategy to use')
    parser.add_argument('--episodes', type=int, default=1000, 
                        help='Number of episodes to train for')
    parser.add_argument('--save-dir', type=str, default='models', 
                        help='Directory to save models to')
    parser.add_argument('--render', action='store_true', 
                        help='Render the game during training')
    return parser.parse_args()


def initialize_game(render=True):
    """Initialize the game engine."""
    pygame.init()
    screen = pygame.display.set_mode(RESOLUTION) if render else None
    board = BOARD.copy()
    board_definition = BoardDefinition(board)
    level_1 = LevelConfig(wall_color='blue', gate_color='white',
                          board_definition=board_definition, power_up_limit=POWER_UP_LIMIT)
    level_init = LevelContentInitializer(level_1, screen)
    game_engine = level_init.init_game_engine()
    return screen, game_engine


def train_ghost(ghost_type: str, strategy: str, num_episodes: int, render: bool = False) -> GhostAgent:
    """
    Train a ghost agent.
    
    Args:
        ghost_type: The type of ghost to train
        strategy: The strategy to use (chase, random, flee)
        num_episodes: The number of episodes to train for
        render: Whether to render the game during training
        
    Returns:
        The trained agent
    """
    print(f"Training {ghost_type} using {strategy} strategy for {num_episodes} episodes...")
    
    # Initialize the game
    screen, game_engine = initialize_game(render=render)
    
    # Create the environment
    render_mode = "human" if render else None
    env = PacmanEnv(ghost_type=ghost_type, game_engine=game_engine, render_mode=render_mode)
    
    # Create the agent
    if strategy == "random":
        agent = RandomGhostAgent(ghost_type=ghost_type)
    else:  # chase or flee
        agent = SmartGhostAgent(ghost_type=ghost_type, strategy=strategy)
    
    # Train the agent
    trained_agent = train_ghost_agent(env, agent, num_episodes)
    
    # Clean up
    pygame.quit()
    
    return trained_agent


def main():
    """Main function."""
    args = parse_args()
    
    # Create save directory if it doesn't exist
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Determine which ghosts to train
    ghost_types = ['blinky', 'pinky', 'inky', 'clyde'] if args.ghost == 'all' else [args.ghost]
    
    # Train each ghost
    for ghost_type in ghost_types:
        agent = train_ghost(ghost_type, args.strategy, args.episodes, args.render)
        
        # Save the agent
        save_path = os.path.join(args.save_dir, f"{ghost_type}_{args.strategy}.agent")
        save_agent(agent, save_path)
        print(f"Saved {ghost_type} agent to {save_path}")


if __name__ == "__main__":
    main()
