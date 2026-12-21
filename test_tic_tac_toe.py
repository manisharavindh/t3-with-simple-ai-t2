"""Unit tests for the Tic-Tac-Toe game and AI opponents."""

import unittest
from unittest.mock import patch

from tic_tac_toe import (
    EMPTY,
    PLAYER_O,
    PLAYER_X,
    WINNING_LINES,
    available_moves,
    check_winner,
    choose_ai_move,
    choose_minimax_move,
    choose_rule_based_move,
    create_board,
    format_board,
    get_game_result,
    is_draw,
    play_round,
)


class TestBoardLogic(unittest.TestCase):
    def test_empty_board(self) -> None:
        board = create_board()
        self.assertEqual(len(board), 9)
        self.assertTrue(all(cell == EMPTY for cell in board))
        self.assertEqual(available_moves(board), list(range(9)))
        self.assertIsNone(check_winner(board))
        self.assertFalse(is_draw(board))
        self.assertIsNone(get_game_result(board))

    def test_all_winning_lines_for_both_players(self) -> None:
        for mark in (PLAYER_X, PLAYER_O):
            for line in WINNING_LINES:
                with self.subTest(mark=mark, line=line):
                    board = create_board()
                    for idx in line:
                        board[idx] = mark
                    self.assertEqual(check_winner(board), mark)
                    self.assertEqual(get_game_result(board), mark)
                    self.assertFalse(is_draw(board))

    def test_draw_detection(self) -> None:
        # X O X
        # X O O
        # O X X
        board = ["X", "O", "X", "X", "O", "O", "O", "X", "X"]
        self.assertIsNone(check_winner(board))
        self.assertTrue(is_draw(board))
        self.assertEqual(get_game_result(board), "draw")

    def test_full_board_with_winner_is_not_draw(self) -> None:
        # X X X
        # O O X
        # O X O
        board = ["X", "X", "X", "O", "O", "X", "O", "X", "O"]
        self.assertEqual(check_winner(board), "X")
        self.assertFalse(is_draw(board))
        self.assertEqual(get_game_result(board), "X")

    def test_format_board_with_and_without_hints(self) -> None:
        board = ["X", EMPTY, "O", EMPTY, "X", EMPTY, EMPTY, EMPTY, EMPTY]
        plain = format_board(board, show_hints=False)
        self.assertIn(" X |   | O ", plain)
        self.assertIn("---+---+---", plain)
        self.assertNotIn("2", plain)

        hinted = format_board(board, show_hints=True)
        self.assertIn(" X | 2 | O ", hinted)
        self.assertIn(" 4 | X | 6 ", hinted)
        self.assertIn(" 7 | 8 | 9 ", hinted)


class TestAIOpponents(unittest.TestCase):
    def test_minimax_takes_immediate_win(self) -> None:
        # O can win at index 2 immediately; X also threatens index 5.
        board = ["O", "O", EMPTY, "X", "X", EMPTY, EMPTY, EMPTY, EMPTY]
        self.assertEqual(choose_minimax_move(board, PLAYER_O, PLAYER_X), 2)

    def test_minimax_blocks_opponent_win(self) -> None:
        board = ["X", "X", EMPTY, EMPTY, "O", EMPTY, EMPTY, EMPTY, EMPTY]
        self.assertEqual(choose_minimax_move(board, PLAYER_O, PLAYER_X), 2)

    def test_rule_based_ai_win_block_and_fallback(self) -> None:
        win_board = ["O", "O", EMPTY, "X", "X", EMPTY, EMPTY, EMPTY, EMPTY]
        self.assertEqual(choose_rule_based_move(win_board, PLAYER_O, PLAYER_X), 2)

        block_board = ["X", EMPTY, "X", EMPTY, "O", EMPTY, EMPTY, EMPTY, EMPTY]
        self.assertEqual(choose_rule_based_move(block_board, PLAYER_O, PLAYER_X), 1)

        center_board = create_board()
        center_board[0] = PLAYER_X
        self.assertEqual(choose_rule_based_move(center_board, PLAYER_O, PLAYER_X), 4)

    def test_choose_ai_move_rejects_unknown_difficulty(self) -> None:
        with self.assertRaises(ValueError):
            choose_ai_move(create_board(), PLAYER_O, PLAYER_X, difficulty="invalid")

    def test_minimax_never_loses_exhaustive(self) -> None:
        """Exhaustively check every possible human move sequence against Minimax."""

        def assert_never_loses(
            board: list[str], turn: str, ai_mark: str, human_mark: str
        ) -> None:
            result = get_game_result(board)
            if result is not None:
                self.assertNotEqual(
                    result,
                    human_mark,
                    f"Minimax ({ai_mark}) lost on board {board}",
                )
                return

            if turn == ai_mark:
                move = choose_minimax_move(board, ai_mark, human_mark)
                board[move] = ai_mark
                assert_never_loses(board, human_mark, ai_mark, human_mark)
                board[move] = EMPTY
            else:
                for move in available_moves(board):
                    board[move] = human_mark
                    assert_never_loses(board, ai_mark, ai_mark, human_mark)
                    board[move] = EMPTY

        # AI plays second as O
        assert_never_loses(create_board(), PLAYER_X, ai_mark=PLAYER_O, human_mark=PLAYER_X)
        # AI plays first as X (start with AI's first optimal move to keep tree compact)
        board = create_board()
        first = choose_minimax_move(board, PLAYER_X, PLAYER_O)
        board[first] = PLAYER_X
        assert_never_loses(board, PLAYER_O, ai_mark=PLAYER_X, human_mark=PLAYER_O)


class TestPlayRound(unittest.TestCase):
    def test_input_validation_and_board_display_after_moves(self) -> None:
        inputs = iter(["abc", "0", "10", "1", "1", "2", "3", "4", "6", "7", "8", "9"])
        outputs: list[str] = []

        outcome = play_round(
            human_mark=PLAYER_X,
            difficulty="simple",
            input_fn=lambda _: next(inputs),
            output_fn=outputs.append,
        )

        transcript = "\n".join(outputs)
        self.assertIn("Invalid input.", transcript)
        self.assertIn("Out of range.", transcript)
        self.assertIn("Square 1 is already taken.", transcript)
        self.assertIn("You placed X on square 1:", transcript)
        self.assertIn("Computer placed O on square", transcript)
        self.assertIn(outcome, ("win", "loss", "draw"))
        # Board separator printed for initial board + every single move made.
        move_lines = [
            line
            for line in outputs
            if "You placed " in line or "Computer placed " in line
        ]
        board_prints = [line for line in outputs if "---+---+---" in line]
        self.assertEqual(len(board_prints), len(move_lines) + 1)

    def test_user_loss_message_against_minimax(self) -> None:
        # Human plays O against X (Minimax); pick losing move 2 first.
        inputs = iter(["2", "4", "6", "7", "8", "9", "3", "1", "5"])
        outputs: list[str] = []
        outcome = play_round(
            human_mark=PLAYER_O,
            difficulty="minimax",
            input_fn=lambda _: next(inputs),
            output_fn=outputs.append,
        )
        transcript = "\n".join(outputs)
        self.assertEqual(outcome, "loss")
        self.assertIn("Computer wins!", transcript)

    def test_draw_message_against_minimax(self) -> None:
        # Optimal human play against Minimax ends in a draw.
        # Human (X) plays 5 -> AI (O) 1; 2 -> 8; 4 -> 6; 3 -> 7; 9 -> draw.
        inputs = iter(["5", "2", "4", "3", "9"])
        outputs: list[str] = []
        outcome = play_round(
            human_mark=PLAYER_X,
            difficulty="minimax",
            input_fn=lambda _: next(inputs),
            output_fn=outputs.append,
        )
        transcript = "\n".join(outputs)
        self.assertEqual(outcome, "draw")
        self.assertIn("It's a draw!", transcript)

    def test_user_win_message(self) -> None:
        inputs = iter(["1", "2", "3"])
        outputs: list[str] = []
        with patch("tic_tac_toe.choose_ai_move", side_effect=[3, 4]):
            outcome = play_round(
                human_mark=PLAYER_X,
                difficulty="simple",
                input_fn=lambda _: next(inputs),
                output_fn=outputs.append,
            )
        transcript = "\n".join(outputs)
        self.assertEqual(outcome, "win")
        self.assertIn("You win!", transcript)


if __name__ == "__main__":
    unittest.main()
