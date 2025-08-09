import os
import urllib.request

# Directory to save images
dir_path = os.path.join(os.path.dirname(__file__), '../gui/assets')
os.makedirs(dir_path, exist_ok=True)


# Mapping of piece names to stable Wikipedia Commons PNG URLs (Staunton set)
pieces = {
    'white_king.png': 'https://upload.wikimedia.org/wikipedia/commons/3/3b/Chess_klt60.png',
    'white_queen.png': 'https://upload.wikimedia.org/wikipedia/commons/4/49/Chess_qlt60.png',
    'white_rook.png': 'https://upload.wikimedia.org/wikipedia/commons/5/5c/Chess_rlt60.png',
    'white_bishop.png': 'https://upload.wikimedia.org/wikipedia/commons/9/9b/Chess_blt60.png',
    'white_knight.png': 'https://upload.wikimedia.org/wikipedia/commons/2/28/Chess_nlt60.png',
    'white_pawn.png': 'https://upload.wikimedia.org/wikipedia/commons/0/04/Chess_plt60.png',
    'black_king.png': 'https://upload.wikimedia.org/wikipedia/commons/e/e3/Chess_kdt60.png',
    'black_queen.png': 'https://upload.wikimedia.org/wikipedia/commons/a/af/Chess_qdt60.png',
    'black_rook.png': 'https://upload.wikimedia.org/wikipedia/commons/a/a0/Chess_rdt60.png',
    'black_bishop.png': 'https://upload.wikimedia.org/wikipedia/commons/8/81/Chess_bdt60.png',
    'black_knight.png': 'https://upload.wikimedia.org/wikipedia/commons/f/f1/Chess_ndt60.png',
    'black_pawn.png': 'https://upload.wikimedia.org/wikipedia/commons/c/cd/Chess_pdt60.png',
}


def download_pieces():
    headers = {'User-Agent': 'chess-ai-bot/1.0 (https://github.com/yourusername/chess_ai_engine)'}
    for name, url in pieces.items():
        dest = os.path.join(dir_path, name)
        print(f'Downloading {name}...')
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req) as response, open(dest, 'wb') as out_file:
            out_file.write(response.read())
    print('All chess piece images downloaded to', dir_path)

if __name__ == '__main__':
    download_pieces()
