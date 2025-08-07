import argparse
import os
import sys
import json

# Add the parent directory to the path so we can import modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ai.open_spiel_agent import SmartGhostAgent, RandomGhostAgent, save_agent


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Test different ghost strategies')
    parser.add_argument('--ghost', type=str, choices=['blinky', 'pinky', 'inky', 'clyde'], 
                        default='blinky', help='Ghost to configure')
    parser.add_argument('--strategy', type=str, choices=['chase', 'flee', 'random', 'mixed'], 
                        default='mixed', help='Strategy to use')
    parser.add_argument('--save-dir', type=str, default='models', 
                        help='Directory to save models to')
    return parser.parse_args()


def create_mixed_strategy():
    """Create a mixed strategy configuration with different strategies for each ghost."""
    strategies = {
        'blinky': 'chase',  # Blinky is aggressive and chases Pac-Man
        'pinky': 'chase',   # Pinky also chases but with different targeting
        'inky': 'random',   # Inky is unpredictable
        'clyde': 'flee'     # Clyde is shy and tends to flee
    }
    return strategies


def main():
    """Main function."""
    args = parse_args()
    
    # Create save directory if it doesn't exist
    os.makedirs(args.save_dir, exist_ok=True)
    
    if args.strategy == 'mixed':
        # Create a mixed strategy configuration
        strategies = create_mixed_strategy()
        
        # Create and save agents for all ghosts
        for ghost_type, strategy in strategies.items():
            print(f"Creating {ghost_type} with {strategy} strategy...")
            
            if strategy == 'random':
                agent = RandomGhostAgent(ghost_type=ghost_type)
            else:
                agent = SmartGhostAgent(ghost_type=ghost_type, strategy=strategy)
            
            # Save the agent
            save_path = os.path.join(args.save_dir, f"{ghost_type}_{strategy}.agent")
            save_agent(agent, save_path)
            print(f"Saved {ghost_type} agent to {save_path}")
    else:
        # Create and save a single agent with the specified strategy
        ghost_type = args.ghost
        strategy = args.strategy
        
        print(f"Creating {ghost_type} with {strategy} strategy...")
        
        if strategy == 'random':
            agent = RandomGhostAgent(ghost_type=ghost_type)
        else:
            agent = SmartGhostAgent(ghost_type=ghost_type, strategy=strategy)
        
        # Save the agent
        save_path = os.path.join(args.save_dir, f"{ghost_type}_{strategy}.agent")
        save_agent(agent, save_path)
        print(f"Saved {ghost_type} agent to {save_path}")
    
    print("\nTo play with these agents, run:")
    print("python ai_pacman.py --ai")
    print("\nEnjoy the game!")


if __name__ == "__main__":
    main()
