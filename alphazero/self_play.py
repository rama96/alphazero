"""
Self-Play Data Generation
==========================
Play complete games of the current model against itself, recording every
position's encoded state, MCTS policy, and (after the game) the outcome.

Key details:
    - Temperature schedule: temp=1 for the first `temp_threshold` moves
      (encourages diverse openings), then greedy (temp→0) for the rest.
    - Data augmentation: each (state, policy) pair is expanded 8× via the
      board's symmetry group (4 rotations × 2 reflections).
    - Value targets are assigned AFTER the game ends, from each position's
      player's perspective.
"""

import numpy as np
from tqdm import trange

from .game import TicTacToe
from .mcts import MCTS


def self_play_game(model, game: TicTacToe, config, device) -> list:
    """
    Play one full game of self-play and return training examples.

    Returns
    -------
    examples : list of (encoded_state, policy_target, value_target)
        encoded_state : np.ndarray, shape (3, 3, 3)
        policy_target : np.ndarray, shape (9,)
        value_target  : float in {-1, 0, +1}
    """
    mcts = MCTS(model, game, config, device)

    state = game.get_initial_state()
    player = 1  # player +1 always starts
    move_count = 0

    # Accumulate (encoded_state, mcts_policy, player) — value filled in later
    trajectory = []

    while True:
        # Get MCTS action probabilities (with exploration noise)
        action_probs = mcts.search(state, player, add_noise=True)

        # ── Encode the state from the current player's perspective ────
        canonical = game.get_canonical_board(state, player)
        encoded = game.get_encoded_state(canonical)

        trajectory.append((encoded, action_probs, player))

        # ── Temperature-based action selection ────────────────────────
        if move_count < config.temp_threshold:
            # Sample proportionally (temp = 1)
            action = np.random.choice(len(action_probs), p=action_probs)
        else:
            # Greedy (temp → 0): pick the most-visited action
            action = np.argmax(action_probs)

        state = game.get_next_state(state, action, player)
        move_count += 1

        # ── Check for game over ───────────────────────────────────────
        value, is_terminal = game.get_value_and_terminated(state, action)

        if is_terminal:
            # `value` is from the last-mover's perspective:
            #   +1 = last mover won,  0 = draw
            # The last mover is `player` (we haven't flipped yet).
            examples = []
            for encoded_state, policy_target, traj_player in trajectory:
                # Value from this position's player's perspective:
                #   If traj_player == player (last mover): v = value
                #   If traj_player != player (opponent):   v = -value
                if traj_player == player:
                    v = value
                else:
                    v = -value

                # ── Data augmentation: 8 symmetries ───────────────────
                symmetries = game.get_symmetries(encoded_state, policy_target)
                for sym_state, sym_policy in symmetries:
                    examples.append((sym_state, sym_policy, v))

            return examples

        # Switch player
        player = -player


def generate_self_play_data(model, game: TicTacToe, config, device) -> list:
    """
    Generate training data from `config.num_self_play_games` games.

    Returns
    -------
    all_examples : list of (encoded_state, policy_target, value_target)
    """
    model.eval()
    all_examples = []

    for _ in trange(config.num_self_play_games, desc="Self-play", leave=False):
        examples = self_play_game(model, game, config, device)
        all_examples.extend(examples)

    return all_examples
