"""
AlphaZero Hyperparameter Configuration
=======================================
Single dataclass holding every tunable knob in the system.
Sensible defaults are set for Tic-Tac-Toe — a small game that
should converge in ~20 iterations on a laptop.
"""

from dataclasses import dataclass


@dataclass
class AlphaZeroConfig:
    # ── Network architecture ──────────────────────────────────────────
    num_res_blocks: int = 4       # number of residual blocks in the trunk
    num_hidden: int = 64          # channels in the shared conv trunk
    lr: float = 0.001             # Adam learning rate
    weight_decay: float = 1e-4    # L2 regularisation (Adam weight_decay)

    # ── MCTS ──────────────────────────────────────────────────────────
    num_simulations: int = 100    # MCTS rollouts per move
    c_puct: float = 1.41          # exploration constant in PUCT formula
    dirichlet_alpha: float = 0.3  # Dir noise parameter (lower → more peaked)
    dirichlet_epsilon: float = 0.25  # blend ratio: (1-ε)*prior + ε*noise

    # ── Self-play ─────────────────────────────────────────────────────
    num_self_play_games: int = 100  # games generated per iteration
    temp_threshold: int = 4         # use temp=1 for first N moves, then greedy

    # ── Training ──────────────────────────────────────────────────────
    num_iterations: int = 25        # outer AlphaZero iterations
    batch_size: int = 64            # SGD mini-batch size
    num_epochs: int = 10            # passes over replay buffer per iteration
    replay_buffer_size: int = 10000 # max training examples kept

    # ── Evaluation ────────────────────────────────────────────────────
    num_eval_games: int = 40        # games played to compare models
    eval_win_threshold: float = 0.55  # new model must beat this to be accepted
