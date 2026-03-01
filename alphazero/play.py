"""
Interactive Human vs. Agent CLI
================================
Play against the trained AlphaZero model in the terminal.

Usage:
    python -m alphazero.play [--checkpoint path/to/model.pt]

The board is displayed with numbered positions:
    0 | 1 | 2
    ---------
    3 | 4 | 5
    ---------
    6 | 7 | 8

You (Human) play as X (+1), the agent plays as O (-1).
"""

import argparse
import sys

import numpy as np
import torch

from .config import AlphaZeroConfig
from .game import TicTacToe
from .model import AlphaZeroNet
from .mcts import MCTS


def display_board_with_numbers(state: np.ndarray) -> str:
    """Show board with move numbers for empty cells."""
    symbols = {1: " X ", -1: " O "}
    lines = []
    for r in range(3):
        row_parts = []
        for c in range(3):
            cell = int(state[r, c])
            if cell == 0:
                row_parts.append(f" {r * 3 + c} ")
            else:
                row_parts.append(symbols[cell])
        lines.append("|".join(row_parts))
    return "\n-----------\n".join(lines)


def play():
    parser = argparse.ArgumentParser(description="Play Tic-Tac-Toe against AlphaZero")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/model_latest.pt",
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--simulations",
        type=int,
        default=100,
        help="Number of MCTS simulations per move",
    )
    args = parser.parse_args()

    config = AlphaZeroConfig(num_simulations=args.simulations)
    game = TicTacToe()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    model = AlphaZeroNet(config.num_res_blocks, config.num_hidden).to(device)
    try:
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint)
        print(f"Loaded model from {args.checkpoint}")
    except FileNotFoundError:
        print(f"No checkpoint found at {args.checkpoint}. Using untrained model.")
    model.eval()

    mcts = MCTS(model, game, config, device)

    print("\n╔═══════════════════════════════════╗")
    print("║   Tic-Tac-Toe vs AlphaZero Agent  ║")
    print("╚═══════════════════════════════════╝")
    print("\nYou are X (player +1). Agent is O (player -1).")
    print("Enter a number 0-8 to place your piece.\n")

    state = game.get_initial_state()
    current_player = 1  # human goes first

    while True:
        print(display_board_with_numbers(state))
        print()

        if current_player == 1:
            # ── Human's turn ──
            valid = game.get_valid_moves(state)
            while True:
                try:
                    move = int(input("Your move (0-8): "))
                    if 0 <= move <= 8 and valid[move] == 1:
                        break
                    else:
                        print("Invalid move. Try again.")
                except (ValueError, EOFError):
                    print("Please enter a number 0-8.")
        else:
            # ── Agent's turn ──
            action_probs = mcts.search(state, current_player, add_noise=False)
            move = int(np.argmax(action_probs))

            # Show the agent's thinking
            print("Agent's move probabilities:")
            for i in range(9):
                if action_probs[i] > 0.001:
                    r, c = divmod(i, 3)
                    print(f"  Position {i} (row {r}, col {c}): {action_probs[i]:.1%}")
            print(f"Agent plays: {move}\n")

        state = game.get_next_state(state, move, current_player)

        # Check game over
        value, is_terminal = game.get_value_and_terminated(state, move)
        if is_terminal:
            print(display_board_with_numbers(state))
            print()
            if value == 0:
                print("It's a draw!")
            elif current_player == 1:
                print("You win! 🎉")
            else:
                print("Agent wins! Better luck next time.")
            break

        current_player = -current_player

    # Ask to play again
    print()
    again = input("Play again? (y/n): ").strip().lower()
    if again == "y":
        play()


if __name__ == "__main__":
    play()
