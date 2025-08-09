import pygame
import chess
import os
from typing import Optional, Tuple
from pathlib import Path

class ChessGUI:
    """Pygame-based chess interface"""
    
    def __init__(self, game_manager, screen_size: int = 800):
        pygame.init()
        
        self.game_manager = game_manager
        self.screen_size = screen_size
        self.square_size = screen_size // 8
        self.screen = pygame.display.set_mode((screen_size + 300, screen_size))
        pygame.display.set_caption("Chess AI Engine - Transformer")
        
        # Colors
        self.WHITE_SQUARE = (240, 217, 181)
        self.BLACK_SQUARE = (181, 136, 99)
        self.HIGHLIGHT_COLOR = (255, 255, 0)
        self.LEGAL_MOVE_COLOR = (0, 255, 0, 100)
        self.LAST_MOVE_COLOR = (255, 255, 0, 50)
        
        # Game state
        self.selected_square = None
        self.legal_moves = []
        self.last_move = None
        self.flip_board = False
        
        # UI elements
        self.font = pygame.font.Font(None, 24)
        self.large_font = pygame.font.Font(None, 48)
        
        # Load assets
        self.piece_images = self.load_piece_images()
        
        # AI settings
        self.ai_thinking = False
        self.current_ai_name = list(game_manager.ai_engines.keys())[0] if game_manager.ai_engines else None
        if self.current_ai_name:
            game_manager.set_ai_engine(self.current_ai_name)
            
    def load_piece_images(self) -> dict:
        """Load chess piece images"""
        pieces = {}
        assets_path = Path(__file__).parent / "assets"
        
        piece_names = {
            'P': 'white_pawn', 'R': 'white_rook', 'N': 'white_knight',
            'B': 'white_bishop', 'Q': 'white_queen', 'K': 'white_king',
            'p': 'black_pawn', 'r': 'black_rook', 'n': 'black_knight',
            'b': 'black_bishop', 'q': 'black_queen', 'k': 'black_king'
        }
        
        for symbol, name in piece_names.items():
            image_path = assets_path / f"{name}.png"
            if image_path.exists():
                image = pygame.image.load(str(image_path))
                pieces[symbol] = pygame.transform.scale(image, (self.square_size, self.square_size))
            else:
                # Create text-based pieces if images not found
                pieces[symbol] = self.create_text_piece(chess.Piece.from_symbol(symbol).unicode_symbol())
                
        return pieces
        
    def create_text_piece(self, symbol: str) -> pygame.Surface:
        """Create text-based piece representation"""
        surface = pygame.Surface((self.square_size, self.square_size), pygame.SRCALPHA)
        font = pygame.font.Font(None, 60)
        text = font.render(symbol, True, (0, 0, 0))
        
        x = (self.square_size - text.get_width()) // 2
        y = (self.square_size - text.get_height()) // 2
        surface.blit(text, (x, y))
        
        return surface
        
    def square_to_coords(self, square: int) -> Tuple[int, int]:
        """Convert chess square to screen coordinates"""
        file = chess.square_file(square)
        rank = chess.square_rank(square)
        
        if self.flip_board:
            x = (7 - file) * self.square_size
            y = rank * self.square_size
        else:
            x = file * self.square_size
            y = (7 - rank) * self.square_size
            
        return x, y
        
    def coords_to_square(self, x: int, y: int) -> Optional[int]:
        """Convert screen coordinates to chess square"""
        if x < 0 or x >= self.screen_size or y < 0 or y >= self.screen_size:
            return None
            
        file = x // self.square_size
        rank = 7 - (y // self.square_size)
        
        if self.flip_board:
            file = 7 - file
            rank = 7 - rank
            
        return chess.square(file, rank)
        
    def draw_board(self):
        """Draw the chess board"""
        for rank in range(8):
            for file in range(8):
                square = chess.square(file, rank)
                x, y = self.square_to_coords(square)
                
                # Square color
                is_light = (file + rank) % 2 == 0
                color = self.WHITE_SQUARE if is_light else self.BLACK_SQUARE
                
                rect = pygame.Rect(x, y, self.square_size, self.square_size)
                pygame.draw.rect(self.screen, color, rect)
                
                # Highlight selected square
                if square == self.selected_square:
                    pygame.draw.rect(self.screen, self.HIGHLIGHT_COLOR, rect, 3)
                    
                # Highlight last move
                if self.last_move and square in [self.last_move.from_square, self.last_move.to_square]:
                    highlight_surface = pygame.Surface((self.square_size, self.square_size))
                    highlight_surface.set_alpha(128)
                    highlight_surface.fill(self.LAST_MOVE_COLOR[:3])
                    self.screen.blit(highlight_surface, (x, y))
                
                # Show legal moves
                if square in [move.to_square for move in self.legal_moves]:
                    pygame.draw.circle(self.screen, (0, 255, 0), 
                                     (x + self.square_size//2, y + self.square_size//2), 
                                     self.square_size//6, 3)
                
                # Draw piece
                piece = self.game_manager.board.piece_at(square)
                if piece and piece.symbol() in self.piece_images:
                    self.screen.blit(self.piece_images[piece.symbol()], (x, y))
                    
    def draw_sidebar(self):
        """Draw information sidebar"""
        sidebar_x = self.screen_size + 10
        y_offset = 10
        
        # Game info
        texts = [
            f"Turn: {'White' if self.game_manager.board.turn else 'Black'}",
            f"Move: {self.game_manager.board.fullmove_number}",
            f"AI: {self.current_ai_name or 'None'}",
            f"Eval: {self.game_manager.get_position_evaluation():.2f}",
            "",
            "Controls:",
            "R - Reset game",
            "F - Flip board", 
            "U - Undo move",
            "1-9 - Switch AI",
            "ESC - Quit"
        ]
        
        for text in texts:
            if text:
                surface = self.font.render(text, True, (0, 0, 0))
                self.screen.blit(surface, (sidebar_x, y_offset))
            y_offset += 25
            
        # Game status
        if self.game_manager.is_game_over():
            result_text = self.game_manager.get_game_result()
            surface = self.large_font.render("GAME OVER", True, (255, 0, 0))
            self.screen.blit(surface, (sidebar_x, y_offset + 50))
            
            surface = self.font.render(result_text, True, (255, 0, 0))
            self.screen.blit(surface, (sidebar_x, y_offset + 100))
            
    def handle_click(self, pos: Tuple[int, int]):
        """Handle mouse click"""
        if self.ai_thinking or self.game_manager.is_game_over():
            return
            
        square = self.coords_to_square(pos[0], pos[1])
        if square is None:
            return
            
        if self.selected_square is None:
            # Select piece
            piece = self.game_manager.board.piece_at(square)
            if piece and piece.color == self.game_manager.board.turn:
                self.selected_square = square
                self.legal_moves = [move for move in self.game_manager.board.legal_moves 
                                  if move.from_square == square]
        else:
            # Try to make move
            move = None
            for legal_move in self.legal_moves:
                if legal_move.to_square == square:
                    move = legal_move
                    break
                    
            if move:
                if self.game_manager.make_move(move):
                    self.last_move = move
                    self.selected_square = None
                    self.legal_moves = []
                    
                    # Trigger AI move
                    if not self.game_manager.is_game_over():
                        self.ai_thinking = True
            else:
                # Reselect or deselect
                piece = self.game_manager.board.piece_at(square)
                if piece and piece.color == self.game_manager.board.turn:
                    self.selected_square = square
                    self.legal_moves = [move for move in self.game_manager.board.legal_moves 
                                      if move.from_square == square]
                else:
                    self.selected_square = None
                    self.legal_moves = []
                    
    def handle_ai_move(self):
        """Handle AI move in separate thread-like manner"""
        if self.ai_thinking and self.current_ai_name:
            ai_move = self.game_manager.get_ai_move(1.0)
            if ai_move:
                self.game_manager.make_move(ai_move)
                self.last_move = ai_move
            self.ai_thinking = False
            
    def handle_keyboard(self, key):
        """Handle keyboard input"""
        if key == pygame.K_r:
            self.game_manager.reset_game()
            self.selected_square = None
            self.legal_moves = []
            self.last_move = None
            
        elif key == pygame.K_f:
            self.flip_board = not self.flip_board
            
        elif key == pygame.K_u:
            if self.game_manager.undo_move():
                self.selected_square = None
                self.legal_moves = []
                
        elif key >= pygame.K_1 and key <= pygame.K_9:
            ai_index = key - pygame.K_1
            ai_names = list(self.game_manager.ai_engines.keys())
            if ai_index < len(ai_names):
                self.current_ai_name = ai_names[ai_index]
                self.game_manager.set_ai_engine(self.current_ai_name)
                
    def run(self):
        """Main game loop"""
        clock = pygame.time.Clock()
        running = True
        
        while running:
            # Handle events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    else:
                        self.handle_keyboard(event.key)
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1:  # Left click
                        self.handle_click(event.pos)
                        
            # Handle AI move
            if self.ai_thinking:
                self.handle_ai_move()
                
            # Draw everything
            self.screen.fill((255, 255, 255))
            self.draw_board()
            self.draw_sidebar()
            
            pygame.display.flip()
            clock.tick(60)
            
        pygame.quit()