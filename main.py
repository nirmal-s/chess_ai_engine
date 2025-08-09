import os
import sys
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from chess_game import ChessGameManager
from gui.pygame_gui import ChessGUI
from ai.transformer_ai import ChessTransformerAI, train_transformer_model
from ai.stockfish_ai import StockfishAI
from utils.chess_utils import setup_logging, load_config

def main():
    """Main entry point for the chess AI engine"""
    parser = argparse.ArgumentParser(description="Chess AI Engine with Transformer")
    parser.add_argument("--mode", choices=["train", "play", "evaluate"], default="play",
                       help="Mode to run: train model, play game, or evaluate performance")
    parser.add_argument("--ai-type", choices=["transformer", "stockfish", "both"], default="transformer",
                       help="Type of AI opponent")
    parser.add_argument("--model-path", type=str, default="ai/models/chess_transformer.pth",
                       help="Path to transformer model file")
    parser.add_argument("--data-path", type=str, default="data/games.pgn",
                       help="Path to PGN training data")
    parser.add_argument("--epochs", type=int, default=None,
                       help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=None,
                       help="Training batch size")
    parser.add_argument("--gui", action="store_true", default=True,
                       help="Use graphical interface")
    
    args = parser.parse_args()
    
    # Setup logging and config
    setup_logging()
    config = load_config()
    
    print("Chess AI Engine - Transformer Based")
    print("==================================")
    
    if args.mode == "train":
        print("Starting training mode...")
        # Use config values if CLI args are not provided
        epochs = args.epochs if args.epochs is not None else config.get("epochs", 10)
        batch_size = args.batch_size if args.batch_size is not None else config.get("batch_size", 32)
        learning_rate = config.get("learning_rate", 1e-4)
        weight_decay = config.get("weight_decay", 0.01)
        train_transformer_model(
            data_path=args.data_path,
            model_save_path=args.model_path,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            weight_decay=weight_decay
        )
        
    elif args.mode == "play":
        print("Starting game mode...")
        
        # Initialize AI opponents
        ai_engines = {}
        
        if args.ai_type in ["transformer", "both"]:
            ai_engines["transformer"] = ChessTransformerAI(args.model_path)
            
        if args.ai_type in ["stockfish", "both"]:
            ai_engines["stockfish"] = StockfishAI()
        
        # Initialize game manager
        game_manager = ChessGameManager(ai_engines)
        
        if args.gui:
            # Start GUI
            gui = ChessGUI(game_manager)
            gui.run()
        else:
            # Console mode
            game_manager.play_console_game()
            
    elif args.mode == "evaluate":
        print("Starting evaluation mode...")
        from utils.chess_utils import evaluate_models
        evaluate_models(args.model_path)

if __name__ == "__main__":
    main()