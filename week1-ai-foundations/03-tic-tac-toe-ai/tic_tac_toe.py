"""
Unbeatable Tic-Tac-Toe AI using the Minimax Algorithm.

Board indices are 0..8 (displayed to the player as positions 1..9):
 1 | 2 | 3
---+---+---
 4 | 5 | 6
---+---+---
 7 | 8 | 9
"""

from typing import List, Optional, Tuple

Board = List[str]

WINNING_LINES: Tuple[Tuple[int, int, int], ...] = (
    (0, 1, 2),  # Top row
    (3, 4, 5),  # Middle row
    (6, 7, 8),  # Bottom row
    (0, 3, 6),  # Left column
    (1, 4, 7),  # Middle column
    (2, 5, 8),  # Right column
    (0, 4, 8),  # Main diagonal
    (2, 4, 6),  # Anti-diagonal
)


def create_board() -> Board:
    """Return an empty 3x3 board represented as a 9-element list."""
    return [" " for _ in range(9)]


def display_board(board: Board) -> None:
    """Print the current 3x3 board cleanly to the terminal."""
    print()
    for row in range(3):
        start = row * 3
        print(f" {board[start]} | {board[start + 1]} | {board[start + 2]} ")
        if row < 2:
            print("---+---+---")
    print()


def display_position_guide() -> None:
    """Show the 1-9 cell numbering guide so players know how to enter moves."""
    print("Position guide:")
    print(" 1 | 2 | 3 ")
    print("---+---+---")
    print(" 4 | 5 | 6 ")
    print("---+---+---")
    print(" 7 | 8 | 9 \n")


def check_winner(board: Board) -> Optional[str]:
    """Return 'X' or 'O' if a player has won, otherwise None."""
    for a, b, c in WINNING_LINES:
        if board[a] != " " and board[a] == board[b] == board[c]:
            return board[a]
    return None


def is_board_full(board: Board) -> bool:
    """Return True when no empty cells remain on the board."""
    return " " not in board


def get_available_moves(board: Board) -> List[int]:
    """Return a list of valid 0-based indices for empty squares."""
    return [idx for idx, cell in enumerate(board) if cell == " "]


def minimax(
    board: Board,
    depth: int,
    is_maximizing: bool,
    ai_mark: str,
    human_mark: str,
) -> int:
    """
    Evaluate the board recursively using Minimax.

    Using `10 - depth` for AI wins and `depth - 10` for human wins encourages
    the AI to win as quickly as possible and prolong losses if unavoidable.
    """
    winner = check_winner(board)
    if winner == ai_mark:
        return 10 - depth
    if winner == human_mark:
        return depth - 10
    if is_board_full(board):
        return 0

    if is_maximizing:
        best_score = -1000
        for move in get_available_moves(board):
            board[move] = ai_mark
            score = minimax(board, depth + 1, False, ai_mark, human_mark)
            board[move] = " "
            best_score = max(best_score, score)
        return best_score

    best_score = 1000
    for move in get_available_moves(board):
        board[move] = human_mark
        score = minimax(board, depth + 1, True, ai_mark, human_mark)
        board[move] = " "
        best_score = min(best_score, score)
    return best_score


def find_best_move(board: Board, ai_mark: str, human_mark: str) -> int:
    """Return the optimal 0-based index for the AI's next move."""
    best_score = -1000
    best_move = -1

    for move in get_available_moves(board):
        board[move] = ai_mark
        score = minimax(board, 0, False, ai_mark, human_mark)
        board[move] = " "
        if score > best_score:
            best_score = score
            best_move = move

    return best_move


def get_human_move(board: Board) -> int:
    """Prompt the human player for a valid move (1-9) and return its 0-based index."""
    while True:
        raw = input("Enter your move (1-9): ").strip()
        try:
            pos = int(raw)
        except ValueError:
            print("Invalid input. Please enter a number between 1 and 9.")
            continue

        if not 1 <= pos <= 9:
            print("Out of range. Please choose a number from 1 to 9.")
            continue

        idx = pos - 1
        if board[idx] != " ":
            print("That square is already occupied. Choose another.")
            continue

        return idx


def choose_player_mark() -> Tuple[str, str]:
    """Let the human pick X (first) or O (second); defaults to X on Enter."""
    while True:
        choice = input("Play as X (first) or O (second)? [X/o]: ").strip().upper()
        if choice in ("", "X"):
            return "X", "O"
        if choice == "O":
            return "O", "X"
        print("Please enter 'X' or 'O'.")


def play_single_game() -> None:
    """Play one complete human-vs-AI Tic-Tac-Toe match."""
    board = create_board()
    human_mark, ai_mark = choose_player_mark()
    current_turn = "X"  # X always moves first in Tic-Tac-Toe

    print(f"\nYou are '{human_mark}'. Computer is '{ai_mark}'.")
    display_position_guide()
    display_board(board)

    while True:
        if current_turn == human_mark:
            move = get_human_move(board)
            board[move] = human_mark
        else:
            print("Computer is thinking...")
            move = find_best_move(board, ai_mark, human_mark)
            board[move] = ai_mark
            print(f"Computer placed '{ai_mark}' at position {move + 1}.")

        display_board(board)

        winner = check_winner(board)
        if winner == human_mark:
            print("Result: You win!")
            return
        if winner == ai_mark:
            print("Result: Computer wins!")
            return
        if is_board_full(board):
            print("Result: It's a draw!")
            return

        current_turn = ai_mark if current_turn == human_mark else human_mark


def main() -> None:
    """Run the Tic-Tac-Toe game loop with a replay prompt."""
    print("==========================================")
    print("        Tic-Tac-Toe AI (Minimax)          ")
    print("==========================================")

    try:
        while True:
            play_single_game()
            again = input("\nPlay again? (y/n): ").strip().lower()
            if again not in ("y", "yes"):
                print("Thanks for playing!")
                break
            print()
    except (EOFError, KeyboardInterrupt):
        print("\nGame exited. Goodbye!")


if __name__ == "__main__":
    main()
