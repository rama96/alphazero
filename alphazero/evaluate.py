"""
Evaluation — Pit Models Against Each Other & Random Baseline
==============================================================
Two player types:
    - RandomPlayer: picks uniformly at random among legal moves.
    - MCTSPlayer:   uses MCTS + neural network, no exploration noise, greedy.

The `pit` function plays `num_games` between two players, alternating who
goes first, and returns a score from player1's perspective.
"""

import numpy as np
import torch

from .game import TicTacToe
from .mcts import MCTS


class RandomPlayer:
    """Baseline: uniform random over legal moves."""

    def __init__(self, game: TicTacToe):
        self.game = game

    def get_action(self, state: np.ndarray, player: int) -> int:
        valid = self.game.get_valid_moves(state)
        valid_actions = np.where(valid == 1)[0]
        return np.random.choice(valid_actions)


class MCTSPlayer:
    """AlphaZero agent: MCTS + neural network, no noise, greedy selection."""

    def __init__(self, model, game: TicTacToe, config, device):
        self.mcts = MCTS(model, game, config, device)
        self.game = game

    def get_action(self, state: np.ndarray, player: int) -> int:
        action_probs = self.mcts.search(state, player, add_noise=False)
        return int(np.argmax(action_probs))


def pit(player1, player2, game: TicTacToe, num_games: int) -> dict:
    """
    Play `num_games` between player1 and player2, alternating who goes first.

    Returns
    -------
    results : dict with keys 'player1_wins', 'player2_wins', 'draws',
              'player1_win_rate'
    """
    p1_wins = 0
    p2_wins = 0
    draws = 0

    for game_idx in range(num_games):
        # Alternate who plays as +1 (first mover)
        if game_idx % 2 == 0:
            players = {1: player1, -1: player2}
        else:
            players = {1: player2, -1: player1}

        state = game.get_initial_state()
        current_player = 1

        while True:
            agent = players[current_player]
            action = agent.get_action(state, current_player)
            state = game.get_next_state(state, action, current_player)

            value, is_terminal = game.get_value_and_terminated(state, action)

            if is_terminal:
                if value == 0:
                    draws += 1
                else:
                    # value=+1 means `current_player` won
                    winner_agent = players[current_player]
                    if winner_agent is player1:
                        p1_wins += 1
                    else:
                        p2_wins += 1
                break

            current_player = -current_player

    total = p1_wins + p2_wins + draws
    return {
        "player1_wins": p1_wins,
        "player2_wins": p2_wins,
        "draws": draws,
        "player1_win_rate": (p1_wins + 0.5 * draws) / total if total > 0 else 0.0,
    }


def evaluate_against_random(model, game: TicTacToe, config, device, num_games: int = 40) -> float:
    """
    Quick sanity check: how well does the model play against random?

    Returns the model's win rate (wins + 0.5*draws) / total.
    """
    model.eval()
    mcts_player = MCTSPlayer(model, game, config, device)
    random_player = RandomPlayer(game)
    results = pit(mcts_player, random_player, game, num_games)
    return results["player1_win_rate"]
