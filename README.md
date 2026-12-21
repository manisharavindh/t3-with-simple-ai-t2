# t3-with-simple-ai-t2

A command-line Tic-Tac-Toe game written in Python (standard library only) where the user plays against a computer AI.

## Features

- **Two AI modes**
  - `minimax` (default): Optimal AI using the Minimax algorithm with depth-adjusted scoring (never loses).
  - `simple`: Rule-based AI (win if possible, block opponent's win, else take center, corner, or side).
- **Clear board display** after every move, with position hints (`1–9`) shown on empty squares while the game is in progress.
- **Accurate outcome detection** for win, loss, and draw conditions, plus input validation and a running score across rounds.

## Run

```bash
python3 tic_tac_toe.py
```

## Run Tests

```bash
python3 -m unittest -v
```
