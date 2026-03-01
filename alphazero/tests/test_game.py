"""
Tests for the Tic-Tac-Toe game engine.
Covers: board operations, win detection, canonical board, encoding shapes, symmetries.
"""

import numpy as np
import pytest

from alphazero.game import TicTacToe


@pytest.fixture
def game():
    return TicTacToe()


class TestBoardOperations:
    def test_initial_state(self, game):
        state = game.get_initial_state()
        assert state.shape == (3, 3)
        assert state.dtype == np.float32
        assert np.all(state == 0)

    def test_get_next_state_immutable(self, game):
        """get_next_state should not modify the original state."""
        state = game.get_initial_state()
        new_state = game.get_next_state(state, 4, 1)
        assert state[1, 1] == 0  # original unchanged
        assert new_state[1, 1] == 1  # new state has the move

    def test_valid_moves_empty_board(self, game):
        state = game.get_initial_state()
        valid = game.get_valid_moves(state)
        assert valid.shape == (9,)
        assert np.all(valid == 1)

    def test_valid_moves_after_moves(self, game):
        state = game.get_initial_state()
        state = game.get_next_state(state, 0, 1)
        state = game.get_next_state(state, 4, -1)
        valid = game.get_valid_moves(state)
        assert valid[0] == 0  # occupied
        assert valid[4] == 0  # occupied
        assert valid[1] == 1  # free
        assert valid.sum() == 7


class TestWinDetection:
    def test_row_win(self, game):
        state = np.array([
            [1, 1, 1],
            [-1, -1, 0],
            [0, 0, 0],
        ], dtype=np.float32)
        value, terminated = game.get_value_and_terminated(state, 2)  # last move at pos 2
        assert terminated is True
        assert value == 1.0

    def test_column_win(self, game):
        state = np.array([
            [1, -1, 0],
            [1, -1, 0],
            [1, 0, 0],
        ], dtype=np.float32)
        value, terminated = game.get_value_and_terminated(state, 6)  # last move at pos 6
        assert terminated is True
        assert value == 1.0

    def test_diagonal_win(self, game):
        state = np.array([
            [1, -1, 0],
            [-1, 1, 0],
            [0, 0, 1],
        ], dtype=np.float32)
        value, terminated = game.get_value_and_terminated(state, 8)
        assert terminated is True
        assert value == 1.0

    def test_anti_diagonal_win(self, game):
        state = np.array([
            [0, 0, -1],
            [1, -1, 0],
            [-1, 1, 1],
        ], dtype=np.float32)
        value, terminated = game.get_value_and_terminated(state, 2)
        assert terminated is True
        assert value == 1.0

    def test_draw(self, game):
        state = np.array([
            [1, -1, 1],
            [1, -1, -1],
            [-1, 1, 1],
        ], dtype=np.float32)
        # Check from the last move (pos 8)
        value, terminated = game.get_value_and_terminated(state, 8)
        assert terminated is True
        assert value == 0.0

    def test_game_not_over(self, game):
        state = np.array([
            [1, 0, 0],
            [0, -1, 0],
            [0, 0, 0],
        ], dtype=np.float32)
        value, terminated = game.get_value_and_terminated(state, 4)
        assert terminated is False


class TestCanonicalBoard:
    def test_player_one_identity(self, game):
        """Canonical board for player +1 should be unchanged."""
        state = np.array([
            [1, -1, 0],
            [0, 1, 0],
            [-1, 0, 0],
        ], dtype=np.float32)
        canonical = game.get_canonical_board(state, 1)
        np.testing.assert_array_equal(canonical, state)

    def test_player_minus_one_flipped(self, game):
        """Canonical board for player -1 should negate all values."""
        state = np.array([
            [1, -1, 0],
            [0, 1, 0],
            [-1, 0, 0],
        ], dtype=np.float32)
        canonical = game.get_canonical_board(state, -1)
        expected = np.array([
            [-1, 1, 0],
            [0, -1, 0],
            [1, 0, 0],
        ], dtype=np.float32)
        np.testing.assert_array_equal(canonical, expected)


class TestEncoding:
    def test_encoded_shape(self, game):
        state = game.get_initial_state()
        encoded = game.get_encoded_state(state)
        assert encoded.shape == (3, 3, 3)
        assert encoded.dtype == np.float32

    def test_encoded_channels(self, game):
        """Check the 3 channels are correct."""
        state = np.array([
            [1, -1, 0],
            [0, 1, 0],
            [-1, 0, 0],
        ], dtype=np.float32)
        encoded = game.get_encoded_state(state)

        # Channel 0: current player pieces (state == +1)
        expected_ch0 = np.array([
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 0],
        ], dtype=np.float32)
        np.testing.assert_array_equal(encoded[0], expected_ch0)

        # Channel 1: opponent pieces (state == -1)
        expected_ch1 = np.array([
            [0, 1, 0],
            [0, 0, 0],
            [1, 0, 0],
        ], dtype=np.float32)
        np.testing.assert_array_equal(encoded[1], expected_ch1)

        # Channel 2: empty squares (state == 0)
        expected_ch2 = np.array([
            [0, 0, 1],
            [1, 0, 1],
            [0, 1, 1],
        ], dtype=np.float32)
        np.testing.assert_array_equal(encoded[2], expected_ch2)

    def test_all_channels_sum_to_one(self, game):
        """Each cell should appear in exactly one channel."""
        state = np.array([
            [1, -1, 0],
            [0, 1, 0],
            [-1, 0, 0],
        ], dtype=np.float32)
        encoded = game.get_encoded_state(state)
        # Sum across channels → should be all 1s
        np.testing.assert_array_equal(encoded.sum(axis=0), np.ones((3, 3)))


class TestSymmetries:
    def test_eight_symmetries(self, game):
        """Should produce exactly 8 (state, policy) pairs."""
        state = game.get_initial_state()
        encoded = game.get_encoded_state(state)
        policy = np.arange(9, dtype=np.float32) / 36.0  # arbitrary policy

        symmetries = game.get_symmetries(encoded, policy)
        assert len(symmetries) == 8

    def test_symmetry_shapes(self, game):
        encoded = np.random.randn(3, 3, 3).astype(np.float32)
        policy = np.ones(9, dtype=np.float32) / 9

        for sym_state, sym_policy in game.get_symmetries(encoded, policy):
            assert sym_state.shape == (3, 3, 3)
            assert sym_policy.shape == (9,)

    def test_identity_is_included(self, game):
        """The first symmetry (0° rotation, no flip) should match the input."""
        encoded = np.random.randn(3, 3, 3).astype(np.float32)
        policy = np.arange(9, dtype=np.float32)

        symmetries = game.get_symmetries(encoded, policy)
        # First entry is 0° rotation, no flip = identity
        np.testing.assert_array_almost_equal(symmetries[0][0], encoded)
        np.testing.assert_array_almost_equal(symmetries[0][1], policy)


class TestDisplay:
    def test_display_empty(self, game):
        state = game.get_initial_state()
        text = game.display(state)
        assert "·" in text

    def test_display_with_pieces(self, game):
        state = np.array([
            [1, -1, 0],
            [0, 0, 0],
            [0, 0, 0],
        ], dtype=np.float32)
        text = game.display(state)
        assert "X" in text
        assert "O" in text
