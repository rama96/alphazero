"""
Monte Carlo Tree Search with PUCT — The Core of AlphaZero
==========================================================
Each MCTS "search" builds a tree from the current game position, using the
neural network to evaluate leaves and guide exploration.

Key concepts:
    - PUCT selection:  UCB = -child.Q + c_puct * P * sqrt(N_parent) / (1 + N_child)
      The negation is crucial: the child's Q is from the child's perspective,
      but we're choosing from the parent's perspective (the opponent).
    - Dirichlet noise at root: encourages exploration during self-play training.
    - Terminal nodes: value is determined by game rules, not the network.

Value perspective convention (read this carefully!):
    - A node's stored value_sum/visit_count (Q) is from the perspective of the
      player whose turn it is AT THAT NODE.
    - When backpropagating, we negate at each level because parent and child
      are opponents.
"""

import math
import numpy as np
import torch

from .game import TicTacToe


class MCTSNode:
    """A single node in the MCTS search tree."""

    __slots__ = [
        "state",           # board state (numpy array)
        "player",          # whose turn it is at this node (+1 or -1)
        "parent",          # parent MCTSNode (None for root)
        "action_taken",    # action that led here from parent
        "children",        # dict: action → MCTSNode
        "visit_count",     # N(s)
        "value_sum",       # W(s) — total value, from this node's player's POV
        "prior",           # P(s,a) — prior probability from parent's policy
        "is_expanded",     # whether children have been created
    ]

    def __init__(self, state, player, parent=None, action_taken=None, prior=0.0):
        self.state = state
        self.player = player
        self.parent = parent
        self.action_taken = action_taken
        self.prior = prior

        self.children = {}
        self.visit_count = 0
        self.value_sum = 0.0
        self.is_expanded = False

    @property
    def Q(self) -> float:
        """Mean value from this node's player's perspective."""
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count


class MCTS:
    """
    AlphaZero-style Monte Carlo Tree Search.

    Usage:
        mcts = MCTS(model, game, config, device)
        action_probs = mcts.search(state, player, add_noise=True)
    """

    def __init__(self, model, game: TicTacToe, config, device):
        self.model = model
        self.game = game
        self.config = config
        self.device = device

    @torch.no_grad()
    def _evaluate(self, state: np.ndarray, player: int):
        """
        Run the neural network on a single board state.

        Returns
        -------
        policy : np.ndarray, shape (9,)  — softmax probabilities
        value  : float                    — from current player's perspective
        """
        canonical = self.game.get_canonical_board(state, player)
        encoded = self.game.get_encoded_state(canonical)

        # (1, 3, 3, 3) tensor
        tensor = torch.tensor(encoded, dtype=torch.float32, device=self.device).unsqueeze(0)

        policy_logits, value = self.model(tensor)

        # Mask illegal moves before softmax
        valid_moves = self.game.get_valid_moves(state)
        policy_logits = policy_logits.squeeze(0).cpu().numpy()

        # Set illegal move logits to -inf so softmax gives them 0
        policy_logits[valid_moves == 0] = -np.inf

        # Stable softmax
        policy = _softmax(policy_logits)

        value = value.item()
        return policy, value

    def search(self, state: np.ndarray, player: int, add_noise: bool = False) -> np.ndarray:
        """
        Run MCTS from the given state and return action probabilities.

        Parameters
        ----------
        state : np.ndarray      — current board (3×3)
        player : int            — current player (+1 or -1)
        add_noise : bool        — add Dirichlet noise at root (for self-play)

        Returns
        -------
        action_probs : np.ndarray, shape (9,)
            Visit-count distribution over actions (sums to 1).
        """
        # Create root node
        root = MCTSNode(state, player)

        # Expand root with neural network evaluation
        policy, _ = self._evaluate(state, player)

        # Add Dirichlet noise at root for exploration during self-play
        if add_noise:
            noise = np.random.dirichlet(
                [self.config.dirichlet_alpha] * self.game.ACTION_SIZE
            )
            valid_moves = self.game.get_valid_moves(state)
            # Only add noise to valid moves
            policy = (
                (1 - self.config.dirichlet_epsilon) * policy
                + self.config.dirichlet_epsilon * noise
            )
            # Re-normalise over valid moves
            policy *= valid_moves
            policy_sum = policy.sum()
            if policy_sum > 0:
                policy /= policy_sum

        self._expand(root, policy)

        # ── Main MCTS loop ────────────────────────────────────────────
        for _ in range(self.config.num_simulations):
            node = root

            # 1. SELECT — walk down the tree via PUCT until we hit a leaf
            while node.is_expanded:
                node = self._select_child(node)

            # At this point `node` is a leaf (not yet expanded).
            # Check if it's a terminal game state.
            # We need the action that led here to check for a win.
            if node.parent is not None:
                value, is_terminal = self.game.get_value_and_terminated(
                    node.state, node.action_taken
                )
                if is_terminal:
                    # `value` is from the last-mover's perspective (node.parent.player).
                    # But we need it from `node.player`'s perspective for backprop.
                    # Since node.player is the opponent of whoever just moved:
                    value = -value  # negate: last-mover won → current player lost
                    self._backpropagate(node, value)
                    continue

            # 2. EXPAND — evaluate with neural network and create children
            policy, value = self._evaluate(node.state, node.player)
            # `value` is from node.player's perspective (the neural net evaluates
            # from the canonical/current player's point of view).
            self._expand(node, policy)

            # 3. BACKPROPAGATE — send value up the tree
            self._backpropagate(node, value)

        # ── Build action probability distribution from root visits ────
        action_probs = np.zeros(self.game.ACTION_SIZE, dtype=np.float32)
        for action, child in root.children.items():
            action_probs[action] = child.visit_count

        # Normalise
        action_probs /= action_probs.sum()
        return action_probs

    def _select_child(self, node: MCTSNode) -> MCTSNode:
        """Select the child with the highest PUCT score."""
        best_score = -float("inf")
        best_child = None

        for child in node.children.values():
            # PUCT formula:
            #   UCB = -child.Q + c_puct * child.prior * sqrt(parent.N) / (1 + child.N)
            #
            # Why negate child.Q?
            #   child.Q is from the child's perspective (the opponent).
            #   A high child.Q means the child (opponent) is doing well,
            #   which is BAD for the parent. So we negate it.
            score = (
                -child.Q
                + self.config.c_puct
                * child.prior
                * math.sqrt(node.visit_count)
                / (1 + child.visit_count)
            )
            if score > best_score:
                best_score = score
                best_child = child

        return best_child

    def _expand(self, node: MCTSNode, policy: np.ndarray):
        """Create child nodes for every legal move."""
        node.is_expanded = True
        valid_moves = self.game.get_valid_moves(node.state)

        for action in range(self.game.ACTION_SIZE):
            if valid_moves[action] == 1:
                child_state = self.game.get_next_state(
                    node.state, action, node.player
                )
                child = MCTSNode(
                    state=child_state,
                    player=-node.player,       # opponent's turn
                    parent=node,
                    action_taken=action,
                    prior=policy[action],
                )
                node.children[action] = child

    def _backpropagate(self, node: MCTSNode, value: float):
        """
        Propagate the evaluation value up the tree.

        `value` starts from `node.player`'s perspective. As we go up
        each level, we negate because parent and child are opponents.
        """
        while node is not None:
            node.visit_count += 1
            node.value_sum += value
            value = -value       # flip perspective for the parent
            node = node.parent


def _softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable softmax, handling -inf values."""
    # Filter out -inf for max computation
    finite_mask = np.isfinite(x)
    if not np.any(finite_mask):
        # All invalid — return uniform (shouldn't happen in normal play)
        return np.ones_like(x) / len(x)
    max_val = x[finite_mask].max()
    e_x = np.exp(x - max_val)
    e_x[~finite_mask] = 0.0
    return e_x / e_x.sum()
