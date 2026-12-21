"""Console Tic-Tac-Toe game where the user plays against a computer AI."""

from __future__ import annotations

from collections.abc import Callable
from typing import Optional

EMPTY = " "
PLAYER_X = "X"
PLAYER_O = "O"

WINNING_LINES: tuple[tuple[int, int, int], ...] = (
    # Rows
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    # Columns
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),
    # Diagonals
    (0, 4, 8),
    (2, 4, 6),
)


def create_board() -> list[str]:
    """Return a new empty 3x3 board represented as a 9-element list."""
    return [EMPTY] * 9


def available_moves(board: list[str]) -> list[int]:
    """Return 0-based indices of all empty squares."""
    return [i for i, cell in enumerate(board) if cell == EMPTY]


def check_winner(board: list[str]) -> Optional[str]:
    """Return 'X' or 'O' if a player has won, otherwise None."""
    for a, b, c in WINNING_LINES:
        if board[a] != EMPTY and board[a] == board[b] == board[c]:
            return board[a]
    return None


def is_draw(board: list[str]) -> bool:
    """Return True if the board is full and neither player has won."""
    return EMPTY not in board and check_winner(board) is None


def get_game_result(board: list[str]) -> Optional[str]:
    """Return 'X', 'O', 'draw', or None if the game is still in progress."""
    winner = check_winner(board)
    if winner is not None:
        return winner
    if EMPTY not in board:
        return "draw"
    return None


def format_board(board: list[str], show_hints: bool = False) -> str:
    """Format the board as a readable ASCII grid.

    When ``show_hints`` is True, empty squares show their 1-9 position number.
    """
    cells = [
        str(i + 1) if (show_hints and cell == EMPTY) else cell
        for i, cell in enumerate(board)
    ]
    rows = [
        f" {cells[0]} | {cells[1]} | {cells[2]} ",
        f" {cells[3]} | {cells[4]} | {cells[5]} ",
        f" {cells[6]} | {cells[7]} | {cells[8]} ",
    ]
    separator = "---+---+---"
    return f"\n{separator}\n".join(rows)


def minimax(
    board: list[str],
    is_maximizing: bool,
    ai_mark: str,
    human_mark: str,
    depth: int = 0,
) -> int:
    """Evaluate a board state using Minimax with depth-adjusted scoring.

    Prefers faster wins (higher score at lower depth) and slower losses
    (less negative score at higher depth).
    """
    winner = check_winner(board)
    if winner == ai_mark:
        return 10 - depth
    if winner == human_mark:
        return depth - 10
    if EMPTY not in board:
        return 0

    if is_maximizing:
        best_score = -100
        for move in available_moves(board):
            board[move] = ai_mark
            score = minimax(board, False, ai_mark, human_mark, depth + 1)
            board[move] = EMPTY
            if score > best_score:
                best_score = score
        return best_score

    best_score = 100
    for move in available_moves(board):
        board[move] = human_mark
        score = minimax(board, True, ai_mark, human_mark, depth + 1)
        board[move] = EMPTY
        if score < best_score:
            best_score = score
    return best_score


def choose_minimax_move(board: list[str], ai_mark: str, human_mark: str) -> int:
    """Return the optimal 0-based move index for the AI using Minimax."""
    moves = available_moves(board)
    if not moves:
        raise ValueError("No available moves on the board.")

    best_score = -100
    best_move = moves[0]
    for move in moves:
        board[move] = ai_mark
        score = minimax(board, False, ai_mark, human_mark, depth=1)
        board[move] = EMPTY
        if score > best_score:
            best_score = score
            best_move = move
    return best_move


def _find_winning_move(board: list[str], mark: str) -> Optional[int]:
    """Return a move index that gives ``mark`` an immediate win, or None."""
    for move in available_moves(board):
        board[move] = mark
        won = check_winner(board) == mark
        board[move] = EMPTY
        if won:
            return move
    return None


def choose_rule_based_move(board: list[str], ai_mark: str, human_mark: str) -> int:
    """Choose a move using simple heuristic rules.

    Priority order:
    1. Take an immediate winning move.
    2. Block the opponent's immediate winning move.
    3. Take the center square.
    4. Take an available corner.
    5. Take any remaining side square.
    """
    moves = available_moves(board)
    if not moves:
        raise ValueError("No available moves on the board.")

    win_move = _find_winning_move(board, ai_mark)
    if win_move is not None:
        return win_move

    block_move = _find_winning_move(board, human_mark)
    if block_move is not None:
        return block_move

    if 4 in moves:
        return 4

    for corner in (0, 2, 6, 8):
        if corner in moves:
            return corner

    return moves[0]


def choose_ai_move(
    board: list[str],
    ai_mark: str,
    human_mark: str,
    difficulty: str = "minimax",
) -> int:
    """Return the AI's chosen 0-based move index for the given difficulty."""
    if difficulty == "simple":
        return choose_rule_based_move(board, ai_mark, human_mark)
    if difficulty == "minimax":
        return choose_minimax_move(board, ai_mark, human_mark)
    raise ValueError(f"Unknown difficulty: {difficulty!r}")


def prompt_human_move(
    board: list[str],
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> int:
    """Prompt the user until they enter a valid empty square (1-9)."""
    while True:
        raw = input_fn("Enter your move (1-9): ").strip()
        if not raw.isdigit():
            output_fn("Invalid input. Please enter a number from 1 to 9.")
            continue
        position = int(raw)
        if not 1 <= position <= 9:
            output_fn("Out of range. Please enter a number from 1 to 9.")
            continue
        index = position - 1
        if board[index] != EMPTY:
            output_fn(f"Square {position} is already taken. Choose another square.")
            continue
        return index


def prompt_choice(
    prompt: str,
    valid: dict[str, str],
    default: str,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> str:
    """Prompt for a choice mapped via ``valid`` keys, returning ``default`` on blank input."""
    while True:
        raw = input_fn(prompt).strip().lower()
        if raw == "":
            return default
        if raw in valid:
            return valid[raw]
        options = ", ".join(valid.keys())
        output_fn(f"Please choose one of: {options}.")


def play_round(
    human_mark: str = PLAYER_X,
    difficulty: str = "minimax",
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> str:
    """Play one complete round of Tic-Tac-Toe.

    Returns 'win' (user won), 'loss' (computer won), or 'draw'.
    """
    ai_mark = PLAYER_O if human_mark == PLAYER_X else PLAYER_X
    board = create_board()
    current_turn = PLAYER_X  # X always goes first.

    output_fn(f"\nYou are {human_mark}. Computer is {ai_mark} ({difficulty} AI).")
    output_fn("Board positions (empty squares show their move number):")
    output_fn(format_board(board, show_hints=True))

    while True:
        if current_turn == human_mark:
            move = prompt_human_move(board, input_fn=input_fn, output_fn=output_fn)
            board[move] = human_mark
            output_fn(f"\nYou placed {human_mark} on square {move + 1}:")
        else:
            move = choose_ai_move(board, ai_mark, human_mark, difficulty=difficulty)
            board[move] = ai_mark
            output_fn(f"\nComputer placed {ai_mark} on square {move + 1}:")

        result = get_game_result(board)
        output_fn(format_board(board, show_hints=result is None))

        if result == human_mark:
            output_fn("\nYou win! Congratulations!")
            return "win"
        if result == ai_mark:
            output_fn("\nComputer wins! Better luck next time.")
            return "loss"
        if result == "draw":
            output_fn("\nIt's a draw!")
            return "draw"

        current_turn = PLAYER_O if current_turn == PLAYER_X else PLAYER_X


def main() -> None:
    """Run the interactive Tic-Tac-Toe game loop."""
    print("=== Tic-Tac-Toe ===")
    try:
        human_mark = prompt_choice(
            "Choose your mark [X/O] (X goes first, default X): ",
            valid={"x": PLAYER_X, "o": PLAYER_O},
            default=PLAYER_X,
        )
        difficulty = prompt_choice(
            "Choose AI mode [minimax/simple] (default minimax): ",
            valid={"minimax": "minimax", "m": "minimax", "simple": "simple", "s": "simple"},
            default="minimax",
        )

        scores = {"win": 0, "loss": 0, "draw": 0}
        while True:
            outcome = play_round(human_mark=human_mark, difficulty=difficulty)
            scores[outcome] += 1
            print(
                f"Score — You: {scores['win']} | Computer: {scores['loss']} | Draws: {scores['draw']}"
            )
            again = prompt_choice(
                "\nPlay again? [y/n] (default y): ",
                valid={"y": "y", "yes": "y", "n": "n", "no": "n"},
                default="y",
            )
            if again == "n":
                print("Thanks for playing!")
                break
    except (EOFError, KeyboardInterrupt):
        print("\nGame exited.")


if __name__ == "__main__":
    main()
