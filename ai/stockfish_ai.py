import chess
import chess.engine
import os
from typing import Optional

class StockfishAI:
    """Interface to Stockfish chess engine"""
    
    def __init__(self, stockfish_path: str = None, skill_level: int = 20, depth: int = 15):
        self.stockfish_path = stockfish_path or self.find_stockfish()
        self.skill_level = skill_level  # 0-20, where 20 is strongest
        self.depth = depth
        self.engine = None
        
        if self.stockfish_path and os.path.exists(self.stockfish_path):
            try:
                self.engine = chess.engine.SimpleEngine.popen_uci(self.stockfish_path)
                self.engine.configure({"Skill Level": skill_level})
                print(f"Stockfish engine loaded from {self.stockfish_path}")
            except Exception as e:
                print(f"Failed to load Stockfish: {e}")
                self.engine = None
        else:
            print("Stockfish not found. Please install Stockfish or provide path.")
    
    def find_stockfish(self) -> Optional[str]:
        """Try to find Stockfish executable"""
        possible_paths = [
            "/usr/bin/stockfish",
            "/usr/local/bin/stockfish",
            "/opt/homebrew/bin/stockfish",  # macOS Homebrew
            "stockfish",  # In PATH
            "stockfish.exe",  # Windows
            "/usr/games/stockfish",  # Some Linux distributions
        ]
        
        for path in possible_paths:
            if os.path.exists(path) or self.is_in_path(path):
                return path
        return None
    
    def is_in_path(self, program: str) -> bool:
        """Check if program is in system PATH"""
        try:
            import shutil
            return shutil.which(program) is not None
        except ImportError:
            return False
    
    def get_best_move(self, board: chess.Board, thinking_time: float = 1.0) -> Optional[chess.Move]:
        """Get best move from Stockfish"""
        if not self.engine:
            # Fallback to random move
            import random
            legal_moves = list(board.legal_moves)
            return random.choice(legal_moves) if legal_moves else None
        
        try:
            result = self.engine.play(board, chess.engine.Limit(time=thinking_time))
            return result.move
        except Exception as e:
            print(f"Stockfish error: {e}")
            return None
    
    def evaluate_position(self, board: chess.Board, time_limit: float = 0.1) -> float:
        """Get position evaluation from Stockfish"""
        if not self.engine:
            return 0.0
        
        try:
            info = self.engine.analyse(board, chess.engine.Limit(time=time_limit))
            score = info["score"].relative
            
            if score.is_mate():
                # Convert mate scores
                mate_in = score.mate()
                return 10.0 if mate_in > 0 else -10.0
            else:
                # Convert centipawn to normalized score
                return max(-10.0, min(10.0, score.score() / 100.0))
        except Exception as e:
            print(f"Stockfish evaluation error: {e}")
            return 0.0
    
    def close(self):
        """Close the engine"""
        if self.engine:
            self.engine.quit()
            self.engine = None