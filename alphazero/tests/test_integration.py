"""
Integration test — Run 1 full AlphaZero iteration with a tiny config.
Verifies the entire pipeline (self-play → train → evaluate) doesn't crash.
"""

import copy

import numpy as np
import torch
import pytest

from alphazero.config import AlphaZeroConfig
from alphazero.game import TicTacToe
from alphazero.model import AlphaZeroNet
from alphazero.self_play import self_play_game, generate_self_play_data
from alphazero.train import ReplayBuffer, train
from alphazero.evaluate import (
    MCTSPlayer,
    RandomPlayer,
    pit,
    evaluate_against_random,
)


@pytest.fixture
def tiny_config():
    """Minimal config for fast integration tests."""
    return AlphaZeroConfig(
        num_res_blocks=1,
        num_hidden=16,
        num_simulations=10,
        num_self_play_games=2,
        num_epochs=2,
        batch_size=8,
        replay_buffer_size=500,
        num_eval_games=4,
        temp_threshold=2,
    )


@pytest.fixture
def setup(tiny_config):
    game = TicTacToe()
    device = torch.device("cpu")
    model = AlphaZeroNet(tiny_config.num_res_blocks, tiny_config.num_hidden).to(device)
    return model, game, tiny_config, device


class TestSelfPlay:
    def test_single_game(self, setup):
        """A single self-play game should return non-empty examples."""
        model, game, config, device = setup
        model.eval()
        examples = self_play_game(model, game, config, device)
        assert len(examples) > 0

        # Each example is (state, policy, value)
        state, policy, value = examples[0]
        assert state.shape == (3, 3, 3)
        assert policy.shape == (9,)
        assert value in [-1.0, 0.0, 1.0]

    def test_generate_multiple_games(self, setup):
        """Generate data from multiple games."""
        model, game, config, device = setup
        model.eval()
        all_examples = generate_self_play_data(model, game, config, device)
        # 2 games * ~5 moves/game * 8 symmetries ≈ 80 examples minimum
        assert len(all_examples) >= 16  # conservative lower bound

    def test_augmented_data(self, setup):
        """Symmetry augmentation should produce 8× more data per position."""
        model, game, config, device = setup
        model.eval()
        examples = self_play_game(model, game, config, device)
        # Total examples should be divisible by 8 (each position → 8 symmetries)
        assert len(examples) % 8 == 0


class TestReplayBuffer:
    def test_add_and_sample(self):
        buf = ReplayBuffer(100)
        examples = [
            (np.zeros((3, 3, 3)), np.ones(9) / 9, 1.0)
            for _ in range(20)
        ]
        buf.add(examples)
        assert len(buf) == 20

        states, policies, values = buf.sample(8)
        assert states.shape == (8, 3, 3, 3)
        assert policies.shape == (8, 9)
        assert values.shape == (8, 1)

    def test_overflow(self):
        """Buffer should discard oldest data when full."""
        buf = ReplayBuffer(10)
        examples = [
            (np.zeros((3, 3, 3)), np.ones(9) / 9, 1.0)
            for _ in range(20)
        ]
        buf.add(examples)
        assert len(buf) == 10  # capped at max_size


class TestTraining:
    def test_training_runs(self, setup):
        """Training loop should run without errors and return losses."""
        model, game, config, device = setup
        buf = ReplayBuffer(500)
        examples = [
            (np.random.randn(3, 3, 3).astype(np.float32),
             np.ones(9, dtype=np.float32) / 9,
             np.random.choice([-1.0, 0.0, 1.0]))
            for _ in range(50)
        ]
        buf.add(examples)
        losses = train(model, buf, config, device)
        assert "total" in losses
        assert "policy" in losses
        assert "value" in losses
        assert losses["total"] > 0


class TestEvaluation:
    def test_pit_random_vs_random(self, setup):
        """Two random players should produce valid results."""
        _, game, config, _ = setup
        p1 = RandomPlayer(game)
        p2 = RandomPlayer(game)
        results = pit(p1, p2, game, 10)
        assert results["player1_wins"] + results["player2_wins"] + results["draws"] == 10
        assert 0 <= results["player1_win_rate"] <= 1.0

    def test_mcts_player(self, setup):
        """MCTSPlayer should work without crashing."""
        model, game, config, device = setup
        model.eval()
        player = MCTSPlayer(model, game, config, device)
        state = game.get_initial_state()
        action = player.get_action(state, 1)
        assert 0 <= action < 9

    def test_evaluate_against_random(self, setup):
        """Should return a valid win rate."""
        model, game, config, device = setup
        win_rate = evaluate_against_random(model, game, config, device, num_games=4)
        assert 0 <= win_rate <= 1.0


class TestFullIteration:
    def test_one_iteration_no_crash(self, setup):
        """
        Run a complete mini-iteration:
            self-play → train → evaluate
        This is the most important integration test.
        """
        model, game, config, device = setup

        # 1. Self-play
        model.eval()
        examples = generate_self_play_data(model, game, config, device)
        assert len(examples) > 0

        # 2. Train
        buf = ReplayBuffer(config.replay_buffer_size)
        buf.add(examples)
        old_state = copy.deepcopy(model.state_dict())
        losses = train(model, buf, config, device)
        assert losses["total"] >= 0

        # 3. Evaluate new vs random
        model.eval()
        win_rate = evaluate_against_random(model, game, config, device, num_games=4)
        assert 0 <= win_rate <= 1.0

        # 4. Model weights should have changed after training
        weights_changed = False
        for key in old_state:
            if not torch.equal(old_state[key], model.state_dict()[key]):
                weights_changed = True
                break
        assert weights_changed, "Model weights should change after training"
