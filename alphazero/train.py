"""
Training Loop — Replay Buffer + Loss Computation
==================================================
Loss function (the AlphaZero objective):
    L = MSE(v_pred, z) + CrossEntropy_soft(logits, pi)

Where:
    v_pred : network's value prediction
    z      : actual game outcome from that position's perspective
    logits : network's raw policy logits
    pi     : MCTS visit-count distribution (soft targets, NOT one-hot)

The soft cross-entropy is computed as:
    -(pi * log_softmax(logits)).sum(dim=1).mean()

L2 regularisation is handled by Adam's `weight_decay` parameter.
"""

import random
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F


class ReplayBuffer:
    """
    Circular replay buffer — old data is automatically discarded when the
    buffer is full. This prevents training on stale data from early iterations.
    """

    def __init__(self, max_size: int):
        self.buffer = deque(maxlen=max_size)

    def add(self, examples: list):
        """Add a list of (state, policy, value) examples."""
        self.buffer.extend(examples)

    def sample(self, batch_size: int):
        """Sample a random mini-batch."""
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        states, policies, values = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(policies, dtype=np.float32),
            np.array(values, dtype=np.float32).reshape(-1, 1),
        )

    def __len__(self):
        return len(self.buffer)


def train(model, replay_buffer: ReplayBuffer, config, device) -> dict:
    """
    Train the model on the replay buffer for `config.num_epochs` epochs.

    Returns
    -------
    losses : dict with keys 'total', 'policy', 'value' — average over all batches.
    """
    model.train()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )

    total_loss_sum = 0.0
    policy_loss_sum = 0.0
    value_loss_sum = 0.0
    num_batches = 0

    for epoch in range(config.num_epochs):
        # Shuffle the buffer into mini-batches
        buffer_list = list(replay_buffer.buffer)
        random.shuffle(buffer_list)

        for i in range(0, len(buffer_list), config.batch_size):
            batch = buffer_list[i : i + config.batch_size]
            if len(batch) < 2:
                continue  # skip tiny final batch

            states, policies, values = zip(*batch)
            states = torch.tensor(np.array(states), dtype=torch.float32, device=device)
            target_policies = torch.tensor(
                np.array(policies), dtype=torch.float32, device=device
            )
            target_values = torch.tensor(
                np.array(values, dtype=np.float32).reshape(-1, 1),
                dtype=torch.float32,
                device=device,
            )

            # Forward pass
            policy_logits, value_pred = model(states)

            # ── Policy loss: soft cross-entropy ───────────────────────
            # pi is a soft distribution from MCTS, so we can't use F.cross_entropy
            # (which expects hard integer labels or requires special handling).
            log_probs = F.log_softmax(policy_logits, dim=1)
            policy_loss = -(target_policies * log_probs).sum(dim=1).mean()

            # ── Value loss: mean squared error ────────────────────────
            value_loss = F.mse_loss(value_pred, target_values)

            # ── Total loss ────────────────────────────────────────────
            loss = policy_loss + value_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss_sum += loss.item()
            policy_loss_sum += policy_loss.item()
            value_loss_sum += value_loss.item()
            num_batches += 1

    if num_batches == 0:
        return {"total": 0.0, "policy": 0.0, "value": 0.0}

    return {
        "total": total_loss_sum / num_batches,
        "policy": policy_loss_sum / num_batches,
        "value": value_loss_sum / num_batches,
    }
