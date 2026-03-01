"""
Tests for MCTS.
Covers: valid distribution, finds winning moves, blocks opponent wins.
"""

import numpy as np
import torch
import pytest

from alphazero.config import AlphaZeroConfig
from alphazero.game import TicTacToe
from alphazero.model import AlphaZeroNet
from alphazero.mcts import MCTS, MCTSNode


@pytest.fixture
def setup():
    """Create game, model, config, device for MCTS tests."""
    config = AlphaZeroConfig(num_simulations=50)  # fewer sims for speed
    game = TicTacToe()
    device = torch.device("cpu")
    model = AlphaZeroNet(config.num_res_blocks, config.num_hidden).to(device)
    model.eval()
    return model, game, config, device


class TestMCTSBasics:
    def test_returns_valid_distribution(self, setup):
        """Action probs should sum to 1 and be non-negative."""
        model, game, config, device = setup
        state = game.get_initial_state()
        mcts = MCTS(model, game, config, device)
        probs = mcts.search(state, player=1, add_noise=False)

        assert probs.shape == (9,)
        assert np.all(probs >= 0)
        np.testing.assert_almost_equal(probs.sum(), 1.0, decimal=5)

    def test_only_legal_moves(self, setup):
        """MCTS should never assign probability to occupied cells."""
        model, game, config, device = setup
        state = np.array([
            [1, -1, 1],
            [-1, 0, 0],
            [0, 0, 0],
        ], dtype=np.float32)
        mcts = MCTS(model, game, config, device)
        probs = mcts.search(state, player=1, add_noise=False)

        valid = game.get_valid_moves(state)
        for i in range(9):
            if valid[i] == 0:
                assert probs[i] == 0.0, f"Illegal move {i} has prob {probs[i]}"

    def test_with_noise(self, setup):
        """Should not crash with Dirichlet noise enabled."""
        model, game, config, device = setup
        state = game.get_initial_state()
        mcts = MCTS(model, game, config, device)
        probs = mcts.search(state, player=1, add_noise=True)
        assert probs.shape == (9,)
        np.testing.assert_almost_equal(probs.sum(), 1.0, decimal=5)


class TestMCTSFindWinningMoves:
    def test_takes_winning_move(self, setup):
        """
        Given a board where player 1 can win by playing position 2,
        MCTS should (almost) always find it.
        """
        model, game, config, device = setup
        # Player 1 has top-left and top-center, can win at top-right (pos 2)
        state = np.array([
            [1, 1, 0],
            [-1, -1, 0],
            [0, 0, 0],
        ], dtype=np.float32)

        # Use more simulations for reliability
        config_strong = AlphaZeroConfig(num_simulations=200)
        mcts = MCTS(model, game, config_strong, device)
        probs = mcts.search(state, player=1, add_noise=False)

        # Position 2 should have the highest probability
        assert np.argmax(probs) == 2, (
            f"Expected winning move 2, got {np.argmax(probs)}. Probs: {probs}"
        )

    def test_blocks_opponent_win(self, setup):
        """
        Player -1 is about to win at position 2. Player 1 should block.
        """
        model, game, config, device = setup
        # Player -1 has (0,0) and (0,1), threatens (0,2) = position 2
        state = np.array([
            [-1, -1, 0],
            [1, 1, 0],
            [0, 0, 0],
        ], dtype=np.float32)

        config_strong = AlphaZeroConfig(num_simulations=200)
        mcts = MCTS(model, game, config_strong, device)
        probs = mcts.search(state, player=1, add_noise=False)

        # Player 1 must block at position 2 or take position 5 to win
        # The best move is position 5 (player 1 wins!) or 2 (block)
        best_move = np.argmax(probs)
        assert best_move in [2, 5], (
            f"Expected block at 2 or win at 5, got {best_move}. Probs: {probs}"
        )


class TestMCTSNode:
    def test_q_zero_initially(self):
        state = np.zeros((3, 3), dtype=np.float32)
        node = MCTSNode(state, player=1)
        assert node.Q == 0.0

    def test_q_after_updates(self):
        state = np.zeros((3, 3), dtype=np.float32)
        node = MCTSNode(state, player=1)
        node.visit_count = 3
        node.value_sum = 1.5
        assert node.Q == pytest.approx(0.5)
