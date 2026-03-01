"""
Tic-Tac-Toe Game Engine — Stateless Design
============================================
Every method takes the current board state as input and returns a new state
(or derived information). No mutable game state is stored — this makes MCTS
trivial because each node just holds a numpy array.

Board representation:
    3×3 numpy array   Player 1 = +1  |  Player -1 = -1  |  Empty = 0

Canonical board:
    state * current_player — so the neural network *always* sees the current
    player's pieces as +1. This halves the effective state space.
"""

import numpy as np


class TicTacToe:
    """Stateless Tic-Tac-Toe engine."""

    ROW_COUNT = 3
    COLUMN_COUNT = 3
    ACTION_SIZE = 9  # one per cell (flattened)

    # ──────────────────────────────────────────────────────────────────
    # Core state methods
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def get_initial_state() -> np.ndarray:
        """Return an empty 3×3 board."""
        return np.zeros((3, 3), dtype=np.float32)

    @staticmethod
    def get_next_state(state: np.ndarray, action: int, player: int) -> np.ndarray:
        """
        Place `player` (+1 or -1) at `action` (0-8) and return the new board.
        The original state is NOT modified.
        """
        new_state = state.copy()
        row, col = divmod(action, 3)
        new_state[row, col] = player
        return new_state

    @staticmethod
    def get_valid_moves(state: np.ndarray) -> np.ndarray:
        """Return a binary mask of length 9: 1 = legal move, 0 = occupied."""
        return (state.reshape(-1) == 0).astype(np.uint8)

    # ──────────────────────────────────────────────────────────────────
    # Win / draw detection
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def get_value_and_terminated(state: np.ndarray, action: int) -> tuple:
        """
        Check if the game is over after the last move `action`.

        Returns
        -------
        (value, is_terminated) : (float, bool)
            value = +1 if the player who just moved won (from *that* player's
            perspective), 0 for a draw, and is_terminated=False if the game
            continues.

        NOTE: `value` is always from the perspective of the player who just
        placed a piece (the "last mover"), NOT the player whose turn is next.
        """
        # Check rows, columns, diagonals for a 3-in-a-row
        row, col = divmod(action, 3)

        # The piece at the action cell
        player = state[row, col]

        # Row check
        if abs(state[row, :].sum()) == 3:
            return 1.0, True

        # Column check
        if abs(state[:, col].sum()) == 3:
            return 1.0, True

        # Main diagonal
        if row == col and abs(state.trace()) == 3:
            return 1.0, True

        # Anti-diagonal
        if row + col == 2 and abs(np.fliplr(state).trace()) == 3:
            return 1.0, True

        # Draw — no empty cells left
        if np.all(state != 0):
            return 0.0, True

        # Game continues
        return 0.0, False

    # ──────────────────────────────────────────────────────────────────
    # Canonical / encoded representations
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def get_canonical_board(state: np.ndarray, player: int) -> np.ndarray:
        """
        Flip the board so that the current player's pieces are always +1.
        This lets the neural network always evaluate from "my" perspective.
        """
        return state * player

    @staticmethod
    def get_encoded_state(state: np.ndarray) -> np.ndarray:
        """
        Encode the canonical board into a (3, 3, 3) tensor with 3 binary channels:
            Channel 0: current player's pieces  (state == +1)
            Channel 1: opponent's pieces         (state == -1)
            Channel 2: empty squares             (state ==  0)

        The network input is (batch, 3, 3, 3) — channels first for PyTorch.
        """
        encoded = np.stack([
            (state == 1).astype(np.float32),   # my pieces
            (state == -1).astype(np.float32),  # opponent pieces
            (state == 0).astype(np.float32),   # empty
        ])  # shape: (3, 3, 3)
        return encoded

    # ──────────────────────────────────────────────────────────────────
    # Display
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def display(state: np.ndarray) -> str:
        """Pretty-print the board.  X = +1,  O = -1,  · = empty."""
        symbols = {1: "X", -1: "O", 0: "·"}
        rows = []
        for r in range(3):
            row_str = " ".join(symbols[int(state[r, c])] for c in range(3))
            rows.append(row_str)
        return "\n".join(rows)

    # ──────────────────────────────────────────────────────────────────
    # Symmetry augmentation (for training data)
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def get_symmetries(state_encoded: np.ndarray, policy: np.ndarray):
        """
        Generate all 8 symmetries (4 rotations × 2 reflections) of a
        (state, policy) pair.

        Parameters
        ----------
        state_encoded : np.ndarray, shape (3, 3, 3)
            The 3-channel encoded board.
        policy : np.ndarray, shape (9,)
            The MCTS visit-count distribution.

        Returns
        -------
        list of (state_encoded, policy) tuples — 8 in total.
        """
        symmetries = []
        policy_board = policy.reshape(3, 3)

        for k in range(4):  # 0°, 90°, 180°, 270°
            # np.rot90 rotates the last two axes by default
            rot_state = np.rot90(state_encoded, k, axes=(1, 2))
            rot_policy = np.rot90(policy_board, k)

            symmetries.append((
                rot_state.copy(),
                rot_policy.reshape(-1).copy(),
            ))

            # Also add the horizontal flip of each rotation
            flip_state = np.flip(rot_state, axis=2)
            flip_policy = np.flip(rot_policy, axis=1)

            symmetries.append((
                flip_state.copy(),
                flip_policy.reshape(-1).copy(),
            ))

        return symmetries
