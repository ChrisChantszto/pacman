from typing import Tuple, Optional
import numpy as np

from model.entity.ghost.ghost import Ghost
from model.entity.ghost.blinky import Blinky
from model.entity.ghost.pinky import Pinky
from model.entity.ghost.inky import Inky
from model.entity.ghost.clyde import Clyde
from model.direction import Direction
from ai.open_spiel_agent import GhostAgent


class AIGhost(Ghost):
    """
    A ghost controlled by an AI agent.
    This ghost uses a trained agent to make decisions instead of the hardcoded behavior.
    """
    
    def __init__(self, *args, **kwargs):
        """Initialize the AI ghost with the same parameters as a regular ghost."""
        self.agent = kwargs.pop('agent', None)
        super().__init__(*args, **kwargs)
        self.use_ai = self.agent is not None
        self.observation = None
    
    def _get_observation(self) -> dict:
        """
        Get the current observation for the AI agent.
        
        Returns:
            A dictionary containing the observation
        """
        # Ghost position
        ghost_pos = np.array([self.location_x, self.location_y], dtype=np.float32)
        
        # Pacman position
        pacman_x, pacman_y = self.player.location_x, self.player.location_y
        pacman_pos = np.array([pacman_x, pacman_y], dtype=np.float32)
        
        # Legal moves
        legal_moves = np.array([
            self.turns.up,
            self.turns.right,
            self.turns.down,
            self.turns.left
        ], dtype=np.int8)
        
        # Get local board state (7x7 grid centered on ghost)
        ghost_tile_x = self.location_x // self.space_params.tile_width
        ghost_tile_y = self.location_y // self.space_params.tile_height
        
        local_board = np.zeros(49, dtype=np.int8)
        idx = 0
        board_height = len(self.board)
        board_width = len(self.board[0]) if board_height > 0 else 0
        
        for y in range(ghost_tile_y - 3, ghost_tile_y + 4):
            for x in range(ghost_tile_x - 3, ghost_tile_x + 4):
                if 0 <= y < board_height and 0 <= x < board_width:
                    local_board[idx] = self.board[y][x]
                else:
                    # Out of bounds is treated as a wall
                    local_board[idx] = 1  # Vertical wall value
                idx += 1
        
        return {
            "ghost_position": ghost_pos,
            "pacman_position": pacman_pos,
            "legal_moves": legal_moves,
            "local_board": local_board
        }
    
    def follow_target(self):
        """
        Override the follow_target method to use AI when available.
        Falls back to the original behavior if AI is not available.
        """
        # Check if we should use AI
        if self.use_ai and not self.is_eaten():
            # Get observation
            self.observation = self._get_observation()
            
            # Get action from agent
            action = self.agent.act(self.observation)
            
            # Convert action to direction
            direction_map = {
                0: Direction.UP,
                1: Direction.RIGHT,
                2: Direction.DOWN,
                3: Direction.LEFT
            }
            direction = direction_map[action]
            
            # Apply the direction
            self._move(direction)
        else:
            # Use the original behavior
            super().follow_target()


class AIBlinky(AIGhost, Blinky):
    """AI-controlled version of Blinky."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)


class AIPinky(AIGhost, Pinky):
    """AI-controlled version of Pinky."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)


class AIInky(AIGhost, Inky):
    """AI-controlled version of Inky."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)


class AIClyde(AIGhost, Clyde):
    """AI-controlled version of Clyde."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
