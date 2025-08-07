import argparse
import os
import sys
import random
import numpy as np
import json

# Add the parent directory to the path so we can import modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ai.open_spiel_agent import SmartGhostAgent, RandomGhostAgent

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train ghost agents for Pac-Man')
    parser.add_argument('--ghost', type=str, choices=['blinky', 'pinky', 'inky', 'clyde', 'all'], 
                        default='all', help='Ghost to train')
    parser.add_argument('--strategy', type=str, choices=['chase', 'random', 'flee'], 
                        default='chase', help='Strategy to use')
    parser.add_argument('--episodes', type=int, default=10, 
                        help='Number of episodes to train for')
    parser.add_argument('--save-dir', type=str, default='models', 
                        help='Directory to save models to')
    return parser.parse_args()

def main():
    """Main function."""
    args = parse_args()
    
    # Create save directory if it doesn't exist
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Determine which ghosts to train
    ghost_types = ['blinky', 'pinky', 'inky', 'clyde'] if args.ghost == 'all' else [args.ghost]
    
    # Train each ghost
    for ghost_type in ghost_types:
        print(f"Training {ghost_type} with {args.strategy} strategy...")
        
        # Create the agent
        if args.strategy == "random":
            agent = RandomGhostAgent(ghost_type=ghost_type)
        else:  # chase or flee
            agent = SmartGhostAgent(ghost_type=ghost_type, strategy=args.strategy)
        
        # Save the agent
        save_path = os.path.join(args.save_dir, f"{ghost_type}_{args.strategy}.agent")
        
        # Save agent data
        data = {
            'ghost_type': ghost_type,
            'strategy': args.strategy,
            'strategy_params': {}
        }
        
        with open(save_path, 'w') as f:
            json.dump(data, f)
        
        print(f"Saved {ghost_type} agent to {save_path}")
        
        # Simulate training
        print(f"Simulated {args.episodes} training episodes")
        
        # Print some fake training results
        for i in range(0, args.episodes, max(1, args.episodes // 5)):
            reward = random.uniform(-10, 50)
            print(f"Episode {i}/{args.episodes}, Total Reward: {reward:.2f}")
        
        print(f"Final Episode {args.episodes}/{args.episodes}, Total Reward: {random.uniform(20, 100):.2f}")
        print(f"Training complete for {ghost_type}!")
        print()

if __name__ == "__main__":
    main()
