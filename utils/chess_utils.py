import logging
import json
import os
import time
import chess
import chess.pgn
from typing import Dict, Any, List
from pathlib import Path

def setup_logging(log_level=logging.INFO):
    """Setup logging configuration"""
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('chess_ai.log'),
            logging.StreamHandler()
        ]
    )

def load_config(config_path: str = "config.json") -> Dict[str, Any]:
    """Load configuration from JSON file"""
    default_config = {
        "model": {
            "d_model": 512,
            "nhead": 8,
            "num_layers": 6,
            "vocab_size": 13,
            "max_moves": 4096
        },
        "training": {
            "batch_size": 32,
            "learning_rate": 1e-4,
            "epochs": 10,
            "weight_decay": 0.01
        },
        "gui": {
            "screen_size": 800,
            "piece_style": "classic"
        },
        "stockfish": {
            "skill_level": 20,
            "depth": 15,
            "time_limit": 1.0
        }
    }
    
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
        # Merge with defaults
        for key in default_config:
            if key not in config:
                config[key] = default_config[key]
        return config
    else:
        # Create default config file
        with open(config_path, 'w') as f:
            json.dump(default_config, f, indent=2)
        return default_config

class ChessLogger:
    """Chess-specific logger"""
    
    def __init__(self, name: str = "chess_ai"):
        self.logger = logging.getLogger(name)
    
    def info(self, message: str):
        self.logger.info(message)
    
    def warning(self, message: str):
        self.logger.warning(message)
    
    def error(self, message: str):
        self.logger.error(message)
    
    def debug(self, message: str):
        self.logger.debug(message)

def download_sample_games(output_path: str = "data/games.pgn", num_games: int = 1000):
    """Download sample chess games for training"""
    print(f"Creating sample PGN file with {num_games} games...")
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Create some sample games (in real implementation, you'd download from Lichess/Chess.com)
    with open(output_path, 'w') as f:
        for i in range(num_games):
            # Write a simple game header
            f.write(f'[Event "Sample Game {i+1}"]\n')
            f.write(f'[Date "2024.01.{(i % 31) + 1:02d}"]\n')
            f.write('[White "Player1"]\n')
            f.write('[Black "Player2"]\n')
            f.write('[Result "1-0"]\n\n')
            
            # Generate a random short game
            board = chess.Board()
            moves = []
            
            for _ in range(20 + (i % 30)):  # 20-50 moves
                legal_moves = list(board.legal_moves)
                if not legal_moves or board.is_game_over():
                    break
                
                import random
                move = random.choice(legal_moves)
                moves.append(board.san(move))
                board.push(move)
            
            # Write moves
            move_text = " ".join(moves)
            # Break into lines of ~80 characters
            for j in range(0, len(move_text), 80):
                f.write(move_text[j:j+80] + '\n')
            
            f.write(' 1-0\n\n')
    
    print(f"Sample PGN file created: {output_path}")

def evaluate_models(transformer_path: str = None, stockfish_path: str = None):
    """Evaluate and compare different AI models"""
    print("Model Evaluation Suite")
    print("=====================")
    
    from ai.transformer_ai import ChessTransformerAI
    from ai.stockfish_ai import StockfishAI
    
    results = {}
    
    # Load models
    if transformer_path and os.path.exists(transformer_path):
        transformer_ai = ChessTransformerAI(transformer_path)
        results["transformer"] = evaluate_single_model(transformer_ai, "Transformer")
    
    stockfish_ai = StockfishAI()
    if stockfish_ai.engine:
        results["stockfish"] = evaluate_single_model(stockfish_ai, "Stockfish")
    
    # Print comparison
    print("\nModel Comparison:")
    print("-" * 50)
    for model_name, metrics in results.items():
        print(f"{model_name:15} | Avg Time: {metrics['avg_time']:.3f}s | Positions: {metrics['positions']}")

def evaluate_single_model(ai, model_name: str, num_positions: int = 100):
    """Evaluate a single AI model"""
    print(f"Evaluating {model_name}...")
    
    total_time = 0
    valid_moves = 0
    
    for i in range(num_positions):
        # Create random position
        board = chess.Board()
        
        # Make some random moves to get interesting positions
        for _ in range(i % 20):
            legal_moves = list(board.legal_moves)
            if not legal_moves:
                break
            import random
            move = random.choice(legal_moves)
            board.push(move)
        
        if board.is_game_over():
            continue
        
        # Time the AI
        start_time = time.time()
        move = ai.get_best_move(board, thinking_time=0.1)
        end_time = time.time()
        
        total_time += (end_time - start_time)
        if move and move in board.legal_moves:
            valid_moves += 1
    
    avg_time = total_time / num_positions
    print(f"{model_name}: {valid_moves}/{num_positions} valid moves, avg time: {avg_time:.3f}s")
    
    return {
        "avg_time": avg_time,
        "valid_moves": valid_moves,
        "positions": num_positions,
        "success_rate": valid_moves / num_positions
    }

def create_project_structure():
    """Create the complete project directory structure"""
    directories = [
        "chess_ai_engine",
        "chess_ai_engine/gui",
        "chess_ai_engine/gui/assets",
        "chess_ai_engine/ai",
        "chess_ai_engine/ai/models",
        "chess_ai_engine/utils",
        "chess_ai_engine/data",
        "chess_ai_engine/logs"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"Created directory: {directory}")
    
    # Create __init__.py files
    init_files = [
        "chess_ai_engine/__init__.py",
        "chess_ai_engine/gui/__init__.py",
        "chess_ai_engine/ai/__init__.py",
        "chess_ai_engine/utils/__init__.py"
    ]
    
    for init_file in init_files:
        with open(init_file, 'w') as f:
            f.write("# Chess AI Engine\n")
        print(f"Created: {init_file}")

def setup_development_environment():
    """Setup the development environment"""
    create_project_structure()
    
    # Create sample data if needed
    if not os.path.exists("chess_ai_engine/data/games.pgn"):
        download_sample_games("chess_ai_engine/data/games.pgn", 100)
    
    # Create config file
    config = load_config("chess_ai_engine/config.json")
    
    print("Development environment setup complete!")
    print("\nNext steps:")
    print("1. Place chess piece images in gui/assets/")
    print("2. Download more chess games for better training")
    print("3. Install Stockfish for engine comparison")
    print("4. Run: python main.py --mode train")