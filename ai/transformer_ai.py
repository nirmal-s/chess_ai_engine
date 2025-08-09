import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
import chess
import chess.pgn
import numpy as np
from typing import Optional, List
import os
from tqdm import tqdm
from pathlib import Path

class ChessEncoder:
    """Handles encoding chess positions and moves"""
    
    def __init__(self):
        self.piece_to_idx = {
            'P': 1, 'N': 2, 'B': 3, 'R': 4, 'Q': 5, 'K': 6,
            'p': 7, 'n': 8, 'b': 9, 'r': 10, 'q': 11, 'k': 12
        }
        self.vocab_size = 13
        self.max_moves = 4096
    
    def encode_position(self, board: chess.Board) -> torch.Tensor:
        position = torch.zeros(64, dtype=torch.long)
        for square in range(64):
            piece = board.piece_at(square)
            if piece:
                position[square] = self.piece_to_idx[piece.symbol()]
        return position
    
    def encode_move(self, move: chess.Move) -> int:
        return move.from_square * 64 + move.to_square
    
    def decode_move(self, move_idx: int) -> chess.Move:
        from_square = move_idx // 64
        to_square = move_idx % 64
        return chess.Move(from_square, to_square)
    
    def get_legal_move_mask(self, board: chess.Board) -> torch.Tensor:
        mask = torch.zeros(self.max_moves, dtype=torch.bool)
        for move in board.legal_moves:
            move_idx = self.encode_move(move)
            mask[move_idx] = True
        return mask

class ChessDataset(Dataset):
    def __init__(self, pgn_file_path: str, max_games: int = 10000):
        self.encoder = ChessEncoder()
        self.positions = []
        self.moves = []
        self.outcomes = []
        
        if os.path.exists(pgn_file_path):
            self.load_games(pgn_file_path, max_games)
        else:
            print(f"PGN file {pgn_file_path} not found. Creating dummy data.")
            self.create_dummy_data()
    
    def load_games(self, pgn_file: str, max_games: int):
        with open(pgn_file, 'r') as f:
            for _ in tqdm(range(max_games), desc="Loading games"):
                game = chess.pgn.read_game(f)
                if game is None:
                    break
                
                result = game.headers.get("Result", "*")
                outcome = self.parse_outcome(result)
                
                board = game.board()
                for move in game.mainline_moves():
                    position = self.encoder.encode_position(board)
                    move_encoding = self.encoder.encode_move(move)
                    
                    self.positions.append(position)
                    self.moves.append(move_encoding)
                    self.outcomes.append(outcome)
                    
                    board.push(move)
                    if board.is_game_over():
                        break
    
    def create_dummy_data(self):
        for _ in range(1000):
            board = chess.Board()
            for _ in range(np.random.randint(5, 30)):
                if list(board.legal_moves):
                    move = np.random.choice(list(board.legal_moves))
                    position = self.encoder.encode_position(board)
                    move_encoding = self.encoder.encode_move(move)
                    
                    self.positions.append(position)
                    self.moves.append(move_encoding)
                    self.outcomes.append(0.5)
                    
                    board.push(move)
                if board.is_game_over():
                    break
    
    def parse_outcome(self, result: str) -> float:
        if result == "1-0":
            return 1.0
        elif result == "0-1":
            return 0.0
        else:
            return 0.5
    
    def __len__(self):
        return len(self.positions)
    
    def __getitem__(self, idx):
        return (
            self.positions[idx],
            torch.tensor(self.moves[idx], dtype=torch.long),
            torch.tensor(self.outcomes[idx], dtype=torch.float32)
        )

class ChessTransformer(nn.Module):
    def __init__(self, vocab_size=13, d_model=512, nhead=8, num_layers=6, max_moves=4096):
        super(ChessTransformer, self).__init__()
        
        self.d_model = d_model
        self.max_moves = max_moves
        
        self.piece_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(64, d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=2048,
            dropout=0.1, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.move_head = nn.Linear(d_model, max_moves)
        self.value_head = nn.Linear(d_model, 1)
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, positions, move_mask=None):
        batch_size, seq_len = positions.shape
        
        piece_emb = self.piece_embedding(positions)
        pos_ids = torch.arange(seq_len, device=positions.device).unsqueeze(0).expand(batch_size, -1)
        pos_emb = self.position_embedding(pos_ids)
        
        embeddings = piece_emb + pos_emb
        embeddings = self.layer_norm(embeddings)
        embeddings = self.dropout(embeddings)
        
        transformer_output = self.transformer(embeddings)
        pooled_output = torch.mean(transformer_output, dim=1)
        
        move_logits = self.move_head(pooled_output)
        value_output = torch.tanh(self.value_head(pooled_output))
        
        if move_mask is not None:
            move_logits = move_logits.masked_fill(~move_mask, -1e9)
        
        return move_logits, value_output

class ChessTransformerAI:
    def __init__(self, model_path: Optional[str] = None):
        self.encoder = ChessEncoder()
        self.model = ChessTransformer()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
        
        self.model.to(self.device)
        self.model.eval()
    
    def load_model(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded transformer model from {path}")
    
    def get_best_move(self, board: chess.Board, thinking_time: float = 1.0) -> Optional[chess.Move]:
        if not list(board.legal_moves):
            return None
        
        with torch.no_grad():
            position = self.encoder.encode_position(board).unsqueeze(0).to(self.device)
            legal_mask = self.encoder.get_legal_move_mask(board).unsqueeze(0).to(self.device)
            
            move_logits, _ = self.model(position, legal_mask)
            move_probs = torch.softmax(move_logits, dim=1)
            
            # Get top moves and try them
            top_moves = torch.topk(move_probs, k=10, dim=1)
            
            for move_idx in top_moves.indices[0]:
                try:
                    move = self.encoder.decode_move(move_idx.item())
                    if move in board.legal_moves:
                        return move
                except:
                    continue
        
            # Fallback to random
            print("[AI] No confident move found, selecting a random move.")
            return np.random.choice(list(board.legal_moves))
    
    def evaluate_position(self, board: chess.Board) -> float:
        with torch.no_grad():
            position = self.encoder.encode_position(board).unsqueeze(0).to(self.device)
            _, position_value = self.model(position)
            return position_value.item()

def train_transformer_model(data_path: str, model_save_path: str, epochs: int = 10, batch_size: int = 32, learning_rate: float = 1e-4, weight_decay: float = 0.01):
    """Train the transformer model"""
    print("Starting transformer training...")
    
    # Create directories
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    
    # Load dataset
    dataset = ChessDataset(data_path, max_games=5000)
    
    # Split dataset
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    # Create model
    model = ChessTransformer(vocab_size=dataset.encoder.vocab_size)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    # Training setup
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    move_criterion = nn.CrossEntropyLoss()
    value_criterion = nn.MSELoss()
    
    best_val_loss = float('inf')

    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for positions, moves, values in pbar:
            positions = positions.to(device)
            moves = moves.to(device)
            values = values.to(device)
            
            optimizer.zero_grad()
            
            move_logits, pred_values = model(positions)
            
            move_loss = move_criterion(move_logits, moves)
            value_loss = value_criterion(pred_values.squeeze(), values)
            total_loss = move_loss + 0.1 * value_loss
            
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += total_loss.item()
            move_pred = torch.argmax(move_logits, dim=1)
            train_correct += (move_pred == moves).sum().item()
            train_total += moves.size(0)
            
            pbar.set_postfix({
                'Loss': f'{total_loss.item():.4f}',
                'Acc': f'{train_correct/train_total:.3f}'
            })
        
        # Validation phase
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for positions, moves, values in val_loader:
                positions = positions.to(device)
                moves = moves.to(device)
                values = values.to(device)
                
                move_logits, pred_values = model(positions)
                
                move_loss = move_criterion(move_logits, moves)
                value_loss = value_criterion(pred_values.squeeze(), values)
                total_loss = move_loss + 0.1 * value_loss
                
                val_loss += total_loss.item()
                move_pred = torch.argmax(move_logits, dim=1)
                val_correct += (move_pred == moves).sum().item()
                val_total += moves.size(0)
        
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        train_acc = train_correct / train_total
        val_acc = val_correct / val_total
        
        print(f"Epoch {epoch+1}: Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.3f}, "
              f"Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.3f}")
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch': epoch,
                'train_loss': avg_train_loss,
                'val_loss': avg_val_loss
            }, model_save_path)
            print(f"Best model saved to {model_save_path}")
    
    print("Training completed!")