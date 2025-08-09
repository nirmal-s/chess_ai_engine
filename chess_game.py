import chess
import chess.pgn
import time
from typing import Optional, Dict, Any
from utils.chess_utils import ChessLogger

class ChessGameManager:
    """Manages chess game logic and AI interactions"""
    
    def __init__(self, ai_engines: Dict[str, Any] = None):
        self.board = chess.Board()
        self.ai_engines = ai_engines or {}
        self.current_ai = None
        self.game_history = []
        self.logger = ChessLogger()
        
        # Game settings
        self.human_color = chess.WHITE
        self.ai_color = chess.BLACK
        self.time_control = None
        
    def reset_game(self):
        """Reset the game to starting position"""
        self.board = chess.Board()
        self.game_history = []
        self.logger.info("Game reset")
        
    def set_ai_engine(self, engine_name: str):
        """Set the active AI engine"""
        if engine_name in self.ai_engines:
            self.current_ai = self.ai_engines[engine_name]
            self.logger.info(f"AI engine set to: {engine_name}")
        else:
            self.logger.warning(f"AI engine '{engine_name}' not found")
            
    def make_move(self, move: chess.Move) -> bool:
        """Make a move on the board"""
        if move in self.board.legal_moves:
            # Log move
            move_san = self.board.san(move)
            self.game_history.append({
                'move': move,
                'san': move_san,
                'fen': self.board.fen(),
                'timestamp': time.time()
            })
            
            self.board.push(move)
            self.logger.info(f"Move played: {move_san}")
            return True
        else:
            self.logger.warning(f"Illegal move attempted: {move}")
            return False
            
    def undo_move(self) -> bool:
        """Undo the last move"""
        if self.board.move_stack:
            self.board.pop()
            if self.game_history:
                self.game_history.pop()
            self.logger.info("Move undone")
            return True
        return False
        
    def get_ai_move(self, thinking_time: float = 1.0) -> Optional[chess.Move]:
        """Get move from current AI engine"""
        if not self.current_ai:
            return None
            
        start_time = time.time()
        move = self.current_ai.get_best_move(self.board, thinking_time)
        elapsed_time = time.time() - start_time
        
        if move:
            self.logger.info(f"AI move calculated in {elapsed_time:.2f}s: {move}")
        
        return move
        
    def get_position_evaluation(self) -> float:
        """Get position evaluation from AI"""
        if not self.current_ai:
            return 0.0
        
        if hasattr(self.current_ai, 'evaluate_position'):
            return self.current_ai.evaluate_position(self.board)
        return 0.0
        
    def is_game_over(self) -> bool:
        """Check if game is over"""
        return self.board.is_game_over()
        
    def get_game_result(self) -> str:
        """Get game result"""
        if self.board.is_checkmate():
            winner = "White" if self.board.turn == chess.BLACK else "Black"
            return f"{winner} wins by checkmate"
        elif self.board.is_stalemate():
            return "Draw by stalemate"
        elif self.board.is_insufficient_material():
            return "Draw by insufficient material"
        elif self.board.is_fivefold_repetition():
            return "Draw by repetition"
        elif self.board.is_seventyfive_moves():
            return "Draw by 75-move rule"
        return "Game in progress"
        
    def export_pgn(self, filename: str = None) -> str:
        """Export game to PGN format"""
        game = chess.pgn.Game()
        game.headers["Event"] = "Chess AI Engine Game"
        game.headers["Result"] = self.board.result()
        
        node = game
        temp_board = chess.Board()
        
        for move_info in self.game_history:
            node = node.add_variation(move_info['move'])
            
        pgn_string = str(game)
        
        if filename:
            with open(filename, 'w') as f:
                f.write(pgn_string)
            self.logger.info(f"Game exported to {filename}")
            
        return pgn_string
        
    def play_console_game(self):
        """Play a game in console mode"""
        print("Starting console chess game...")
        print("Enter moves in UCI format (e.g., e2e4) or 'quit' to exit")
        
        if self.ai_engines:
            ai_name = list(self.ai_engines.keys())[0]
            self.set_ai_engine(ai_name)
            
        while not self.is_game_over():
            print(f"\n{self.board}")
            print(f"Turn: {'White' if self.board.turn else 'Black'}")
            
            if self.board.turn == self.human_color:
                # Human move
                while True:
                    try:
                        move_input = input("Your move: ").strip().lower()
                        if move_input == 'quit':
                            return
                        
                        move = chess.Move.from_uci(move_input)
                        if self.make_move(move):
                            break
                        else:
                            print("Illegal move! Try again.")
                    except ValueError:
                        print("Invalid move format! Use UCI notation (e.g., e2e4)")
                        
            else:
                # AI move
                print("AI thinking...")
                ai_move = self.get_ai_move(2.0)
                if ai_move:
                    self.make_move(ai_move)
                    evaluation = self.get_position_evaluation()
                    print(f"AI plays: {ai_move} (eval: {evaluation:.2f})")
                    
        print(f"\nGame Over! {self.get_game_result()}")