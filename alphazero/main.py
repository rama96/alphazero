"""
Main Orchestrator — The Full AlphaZero Loop
=============================================
For each iteration:
    1. Self-play  → generate training data with current model
    2. Train      → update network on replay buffer
    3. Evaluate   → new model vs old model — accept only if win_rate > threshold
    4. Sanity     → measure win rate vs random player
    5. Checkpoint → save model state dict

Usage:
    python -m alphazero.main
"""

import copy
import os

import torch

from .config import AlphaZeroConfig
from .game import TicTacToe
from .model import AlphaZeroNet
from .self_play import generate_self_play_data
from .train import ReplayBuffer, train
from .evaluate import MCTSPlayer, RandomPlayer, pit, evaluate_against_random


def main():
    # ── Setup ─────────────────────────────────────────────────────────
    config = AlphaZeroConfig()
    game = TicTacToe()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = AlphaZeroNet(config.num_res_blocks, config.num_hidden).to(device)
    replay_buffer = ReplayBuffer(config.replay_buffer_size)

    os.makedirs("checkpoints", exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  AlphaZero Training — Tic-Tac-Toe")
    print(f"  Iterations: {config.num_iterations}")
    print(f"  Self-play games/iter: {config.num_self_play_games}")
    print(f"  MCTS simulations/move: {config.num_simulations}")
    print(f"{'='*60}\n")

    best_model_state = copy.deepcopy(model.state_dict())

    for iteration in range(1, config.num_iterations + 1):
        print(f"\n{'─'*60}")
        print(f"  Iteration {iteration}/{config.num_iterations}")
        print(f"{'─'*60}")

        # ── 1. Self-play ──────────────────────────────────────────────
        print("\n[1/4] Generating self-play data...")
        examples = generate_self_play_data(model, game, config, device)
        replay_buffer.add(examples)
        print(f"  Generated {len(examples)} examples "
              f"(buffer size: {len(replay_buffer)})")

        # ── 2. Train ──────────────────────────────────────────────────
        print("\n[2/4] Training...")
        # Save old model for comparison
        old_model_state = copy.deepcopy(model.state_dict())

        losses = train(model, replay_buffer, config, device)
        print(f"  Loss — total: {losses['total']:.4f}  "
              f"policy: {losses['policy']:.4f}  "
              f"value: {losses['value']:.4f}")

        # ── 3. Evaluate new vs old ────────────────────────────────────
        print("\n[3/4] Evaluating new model vs old model...")
        old_model = AlphaZeroNet(config.num_res_blocks, config.num_hidden).to(device)
        old_model.load_state_dict(old_model_state)
        old_model.eval()
        model.eval()

        new_player = MCTSPlayer(model, game, config, device)
        old_player = MCTSPlayer(old_model, game, config, device)
        results = pit(new_player, old_player, game, config.num_eval_games)

        new_win_rate = results["player1_win_rate"]
        print(f"  New model win rate vs old: {new_win_rate:.1%} "
              f"(W:{results['player1_wins']} L:{results['player2_wins']} "
              f"D:{results['draws']})")

        if new_win_rate >= config.eval_win_threshold:
            print("  ✓ New model accepted!")
            best_model_state = copy.deepcopy(model.state_dict())
        else:
            print("  ✗ New model rejected — reverting to previous best.")
            model.load_state_dict(best_model_state)

        # ── 4. Sanity check vs random ─────────────────────────────────
        print("\n[4/4] Sanity check vs random player...")
        random_win_rate = evaluate_against_random(
            model, game, config, device, num_games=config.num_eval_games
        )
        print(f"  Win rate vs random: {random_win_rate:.1%}")

        # ── 5. Checkpoint ─────────────────────────────────────────────
        checkpoint_path = f"checkpoints/model_iter_{iteration:03d}.pt"
        torch.save(model.state_dict(), checkpoint_path)
        torch.save(model.state_dict(), "checkpoints/model_latest.pt")
        print(f"  Saved checkpoint: {checkpoint_path}")

    print(f"\n{'='*60}")
    print(f"  Training complete!")
    print(f"  Final model saved to checkpoints/model_latest.pt")
    print(f"  Run `python -m alphazero.play` to play against the agent.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
