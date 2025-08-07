import sys
import os
import argparse

# Add the parent directory to the path so we can import modules
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from model.board_definition import BoardDefinition
from model.level_config import LevelConfig
from settings import *
from levels.level_content_initializer import LevelContentInitializer
from model.direction import Direction
from model.entity.ghost.ai_ghost import AIBlinky, AIPinky, AIInky, AIClyde
from ai.open_spiel_agent import SmartGhostAgent, RandomGhostAgent, load_agent


class AIGame:
    def __init__(self, use_ai_ghosts=False, agent_dir='models'):
        """
        Initialize the game with AI ghosts.
        
        Args:
            use_ai_ghosts: Whether to use AI-controlled ghosts
            agent_dir: Directory containing trained agent models
        """
        pygame.init()
        self.screen = pygame.display.set_mode(RESOLUTION)
        pygame.display.set_caption("Pac-Man with AI Ghosts")
        self.timer = pygame.time.Clock()
        self.use_ai_ghosts = use_ai_ghosts
        self.agent_dir = agent_dir
        self.game_engine = self.init()
        self.game_start_sfx = pygame.mixer.Sound('media/game_start.wav')

    def init(self):
        board = BOARD.copy()
        board_definition = BoardDefinition(board)
        level_1 = LevelConfig(wall_color='blue', gate_color='white',
                              board_definition=board_definition, power_up_limit=POWER_UP_LIMIT)
        level_init = LevelContentInitializer(level_1, self.screen)
        
        # Use the standard initialization
        game_engine = level_init.init_game_engine()
        
        # If AI ghosts are enabled, replace the standard ghosts with AI ghosts
        if self.use_ai_ghosts:
            # Store the original ghosts for reference
            original_ghosts = game_engine.ghosts
            ai_ghosts = []
            
            for i, ghost in enumerate(original_ghosts):
                ghost_class = ghost.__class__.__name__.lower()
                
                # Create an agent for the ghost
                try:
                    # Try to load a trained agent - check for both formats
                    agent_path = os.path.join(self.agent_dir, f"{ghost_class}_chase.agent")
                    if not os.path.exists(agent_path):
                        agent_path = os.path.join(self.agent_dir, f"{ghost_class}_flee.agent")
                    if not os.path.exists(agent_path):
                        agent_path = os.path.join(self.agent_dir, f"{ghost_class}_random.agent")
                    
                    if os.path.exists(agent_path):
                        agent = load_agent(agent_path, ghost_class)
                        print(f"Loaded trained agent for {ghost_class} from {agent_path}")
                    else:
                        # Fall back to a smart agent with chase strategy
                        agent = SmartGhostAgent(ghost_class, strategy="chase")
                        print(f"Using chase strategy for {ghost_class} (no trained agent found)")
                except Exception as e:
                    print(f"Error loading agent for {ghost_class}: {e}")
                    agent = RandomGhostAgent(ghost_class)
                
                # Create the AI ghost
                if ghost_class == "blinky":
                    ai_ghost = AIBlinky(
                        center_position=(ghost.location_x, ghost.location_y),
                        assets=ghost.assets,
                        frightened_assets=ghost.frightened_assets,
                        eaten_assets=ghost.eaten_assets,
                        blink_assets=ghost.blink_assets,
                        player=ghost.player,
                        turns=ghost.turns,
                        space_params=ghost.space_params,
                        home_corner=ghost.home_corner,
                        ghost_house_location=ghost.ghost_house_location,
                        ghost_house_exit=ghost.ghost_house_exit,
                        velocity=ghost.velocity,
                        agent=agent
                    )
                elif ghost_class == "pinky":
                    ai_ghost = AIPinky(
                        center_position=(ghost.location_x, ghost.location_y),
                        assets=ghost.assets,
                        frightened_assets=ghost.frightened_assets,
                        eaten_assets=ghost.eaten_assets,
                        blink_assets=ghost.blink_assets,
                        player=ghost.player,
                        turns=ghost.turns,
                        space_params=ghost.space_params,
                        home_corner=ghost.home_corner,
                        ghost_house_location=ghost.ghost_house_location,
                        ghost_house_exit=ghost.ghost_house_exit,
                        velocity=ghost.velocity,
                        agent=agent
                    )
                elif ghost_class == "inky":
                    ai_ghost = AIInky(
                        center_position=(ghost.location_x, ghost.location_y),
                        assets=ghost.assets,
                        frightened_assets=ghost.frightened_assets,
                        eaten_assets=ghost.eaten_assets,
                        blink_assets=ghost.blink_assets,
                        player=ghost.player,
                        turns=ghost.turns,
                        space_params=ghost.space_params,
                        home_corner=ghost.home_corner,
                        ghost_house_location=ghost.ghost_house_location,
                        ghost_house_exit=ghost.ghost_house_exit,
                        velocity=ghost.velocity,
                        blinky=original_ghosts[0],  # Inky needs Blinky for targeting
                        agent=agent
                    )
                elif ghost_class == "clyde":
                    ai_ghost = AIClyde(
                        center_position=(ghost.location_x, ghost.location_y),
                        assets=ghost.assets,
                        frightened_assets=ghost.frightened_assets,
                        eaten_assets=ghost.eaten_assets,
                        blink_assets=ghost.blink_assets,
                        player=ghost.player,
                        turns=ghost.turns,
                        space_params=ghost.space_params,
                        home_corner=ghost.home_corner,
                        ghost_house_location=ghost.ghost_house_location,
                        ghost_house_exit=ghost.ghost_house_exit,
                        velocity=ghost.velocity,
                        agent=agent
                    )
                
                # Copy other attributes
                ai_ghost.board = ghost.board
                ai_ghost.sfx = ghost.sfx
                
                # Set initial position if it exists
                if hasattr(ghost, 'initial_position'):
                    ai_ghost.initial_position = ghost.initial_position
                else:
                    # Use current position as initial position
                    ai_ghost.initial_position = (ghost.location_x, ghost.location_y)
                
                ai_ghosts.append(ai_ghost)
            
            # Replace the ghosts in the game engine
            game_engine.ghosts = ai_ghosts
            
        return game_engine

    def update(self):
        self.timer.tick(FPS)
        self.game_engine.tick()
        pygame.display.flip()

    def draw(self):
        self.screen.fill([12, 2, 25])

    def check_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_LEFT:
                    self.game_engine.direction_command = Direction.LEFT
                if event.key == pygame.K_RIGHT:
                    self.game_engine.direction_command = Direction.RIGHT
                if event.key == pygame.K_DOWN:
                    self.game_engine.direction_command = Direction.DOWN
                if event.key == pygame.K_UP:
                    self.game_engine.direction_command = Direction.UP
                if event.key == pygame.K_SPACE and self.game_engine.game_over:
                    pygame.init()
                    self.game_start_sfx.play()
                    self.game_engine = self.init()
            if event.type == GHOST_EATEN_EVENT:
                self.game_engine.play_ghost_runsaway_sound()
            if event.type == PLAYER_EATEN_EVENT:
                self.game_engine.play_player_eaten_sound()

    def run(self):
        self.game_start_sfx.play()
        while True:
            self.check_events()
            self.update()
            self.draw()


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Run Pac-Man with AI ghosts')
    parser.add_argument('--ai', action='store_true', help='Use AI-controlled ghosts')
    parser.add_argument('--agent-dir', type=str, default='models', 
                        help='Directory containing trained agent models')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    game = AIGame(use_ai_ghosts=args.ai, agent_dir=args.agent_dir)
    game.run()
