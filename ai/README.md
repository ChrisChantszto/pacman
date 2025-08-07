# Pac-Man AI Training with Gymnasium

This directory contains the implementation for training AI agents to control the ghosts in the Pac-Man game using Gymnasium.

## Overview

The AI implementation consists of several components:

1. **Gymnasium Environment (`pacman_env.py`)**: A Gymnasium-compatible environment that wraps the Pac-Man game for reinforcement learning.
2. **Ghost Agents (`open_spiel_agent.py`)**: Implementation of ghost agents with different strategies (despite the filename, Open Spiel is no longer used).
3. **AI Ghost Implementation (`ai_ghost.py`)**: Modified ghost classes that can be controlled by AI agents.
4. **Training Scripts**: 
   - `train_ghosts.py`: A script to train ghost agents using the Gymnasium environment.
   - `simple_train.py`: A simplified training script that doesn't require rendering.
5. **AI Game (`ai_pacman.py`)**: A modified version of the main game that can use AI-controlled ghosts.

## Installation

Make sure you have installed the required dependencies:

```bash
pip install -r requirements.txt
```

## Training Ghosts

There are two ways to train ghost agents:

### 1. Using the simplified training script (recommended)

The `simple_train.py` script provides a simplified way to train ghost agents without requiring rendering:

```bash
# Train all ghosts using chase strategy for 20 episodes
python ai/simple_train.py --ghost all --strategy chase --episodes 20

# Train only Blinky using flee strategy for 10 episodes
python ai/simple_train.py --ghost blinky --strategy flee --episodes 10

# Train Pinky using random strategy
python ai/simple_train.py --ghost pinky --strategy random --episodes 15
```

Available options:
- `--ghost`: Ghost to train (`blinky`, `pinky`, `inky`, `clyde`, or `all`)
- `--strategy`: Strategy to use (`chase`, `flee`, or `random`)
- `--episodes`: Number of episodes to train for
- `--save-dir`: Directory to save models to (default: `models`)

### 2. Using the full training script

The `train_ghosts.py` script provides a more comprehensive training experience with the Gymnasium environment:

```bash
# Train all ghosts using chase strategy for 100 episodes
python ai/train_ghosts.py --ghost all --strategy chase --episodes 100

# Train only Blinky using random strategy for 50 episodes
python ai/train_ghosts.py --ghost blinky --strategy random --episodes 50

# Train with rendering enabled to visualize the training process
python ai/train_ghosts.py --ghost pinky --strategy flee --render
```

Available options:
- `--ghost`: Ghost to train (`blinky`, `pinky`, `inky`, `clyde`, or `all`)
- `--strategy`: Strategy to use (`chase`, `flee`, or `random`)
- `--episodes`: Number of episodes to train for
- `--save-dir`: Directory to save models to (default: `models`)
- `--render`: Render the game during training

## Playing with AI Ghosts

To play the game with AI-controlled ghosts, use the `ai_pacman.py` script:

```bash
# Play with standard ghosts
python ai_pacman.py

# Play with AI-controlled ghosts
python ai_pacman.py --ai

# Specify a custom directory for trained agents
python ai_pacman.py --ai --agent-dir my_models
```

## Implementation Details

### Gymnasium Environment

The Gymnasium environment provides a standard interface for reinforcement learning algorithms. The observation space includes:
- Ghost position
- Pacman position
- Legal moves
- Local board state around the ghost

The action space consists of four discrete actions: UP, RIGHT, DOWN, LEFT.

### Ghost Agents

The ghost agents implement different strategies for controlling the ghosts:

1. **RandomGhostAgent**: Selects a random legal action at each step.
2. **SmartGhostAgent**: Implements three different strategies:
   - **Chase**: The ghost moves toward Pac-Man, trying to catch him.
   - **Flee**: The ghost moves away from Pac-Man, trying to avoid him.
   - **Random**: The ghost moves randomly, similar to RandomGhostAgent.

### AI Ghost Implementation

The AI ghost classes extend the original ghost classes and override the `follow_target` method to use AI agents for decision making when available.

### Agent Serialization

Agents are saved and loaded using a simple JSON format that stores:
- The ghost type
- The strategy used
- Any additional strategy parameters

## Customization

You can customize the ghost behavior by:
1. Modifying the existing strategies in the `SmartGhostAgent` class
2. Creating new ghost agent classes that implement the `GhostAgent` interface
3. Adjusting the parameters in the training scripts

## Future Improvements

- Implement more sophisticated strategies based on reinforcement learning
- Add support for multi-agent training where ghosts learn to cooperate
- Improve the reward function for better ghost behavior
- Add visualization tools for analyzing agent performance
- Implement adaptive difficulty where ghost strategies change based on player performance
