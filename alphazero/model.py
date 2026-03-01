"""
Neural Network — ResNet with Dual Policy/Value Heads
=====================================================
Architecture (for a 3×3 Tic-Tac-Toe board):

    Input: (batch, 3, 3, 3)   — 3-channel encoded board
           ↓
    Initial Conv2d(3 → 64, 3×3, pad=1) + BatchNorm + ReLU
           ↓
    4 × ResBlock(64 → 64)     — skip connections
           ↓  ↓
    Policy Head               Value Head
    Conv2d(64→32, 1×1)        Conv2d(64→3, 1×1)
    BN + ReLU                 BN + ReLU
    Flatten(288)              Flatten(27)
    Linear(288→9)             Linear(27→64) → ReLU → Linear(64→1) → Tanh

Outputs:
    policy_logits : (batch, 9)   — raw logits, masking/softmax applied externally
    value         : (batch, 1)   — win probability in [-1, +1]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    """
    Standard residual block:  Conv → BN → ReLU → Conv → BN → (+skip) → ReLU
    Kernel size 3×3 with padding=1 preserves spatial dimensions.
    """

    def __init__(self, num_hidden: int):
        super().__init__()
        self.conv1 = nn.Conv2d(num_hidden, num_hidden, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(num_hidden)
        self.conv2 = nn.Conv2d(num_hidden, num_hidden, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(num_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        x = x + residual  # skip connection
        x = F.relu(x)
        return x


class AlphaZeroNet(nn.Module):
    """
    Full AlphaZero network: shared ResNet trunk → policy head + value head.
    """

    def __init__(self, num_res_blocks: int = 4, num_hidden: int = 64):
        super().__init__()

        # Board dimensions for Tic-Tac-Toe
        self.board_size = 3
        self.action_size = 9
        self.num_hidden = num_hidden

        # ── Shared trunk ──────────────────────────────────────────────
        self.initial_conv = nn.Conv2d(3, num_hidden, kernel_size=3, padding=1)
        self.initial_bn = nn.BatchNorm2d(num_hidden)

        self.res_blocks = nn.ModuleList([
            ResBlock(num_hidden) for _ in range(num_res_blocks)
        ])

        # ── Policy head ───────────────────────────────────────────────
        # Conv 1×1 reduces channels: 64 → 32, spatial stays 3×3
        # Flatten: 32 * 3 * 3 = 288
        self.policy_conv = nn.Conv2d(num_hidden, 32, kernel_size=1)
        self.policy_bn = nn.BatchNorm2d(32)
        self.policy_fc = nn.Linear(32 * self.board_size * self.board_size, self.action_size)

        # ── Value head ────────────────────────────────────────────────
        # Conv 1×1 reduces channels: 64 → 3, spatial stays 3×3
        # Flatten: 3 * 3 * 3 = 27
        self.value_conv = nn.Conv2d(num_hidden, 3, kernel_size=1)
        self.value_bn = nn.BatchNorm2d(3)
        self.value_fc1 = nn.Linear(3 * self.board_size * self.board_size, 64)
        self.value_fc2 = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor):
        """
        Parameters
        ----------
        x : torch.Tensor, shape (batch, 3, 3, 3)
            Encoded board states.

        Returns
        -------
        policy_logits : (batch, 9)  — raw logits (no softmax)
        value         : (batch, 1)  — predicted value in [-1, +1]
        """
        # ── Shared trunk ──
        x = F.relu(self.initial_bn(self.initial_conv(x)))
        for block in self.res_blocks:
            x = block(x)

        # ── Policy head ──
        p = F.relu(self.policy_bn(self.policy_conv(x)))
        p = p.view(p.size(0), -1)          # flatten: (batch, 288)
        p = self.policy_fc(p)              # (batch, 9) raw logits

        # ── Value head ──
        v = F.relu(self.value_bn(self.value_conv(x)))
        v = v.view(v.size(0), -1)          # flatten: (batch, 27)
        v = F.relu(self.value_fc1(v))      # (batch, 64)
        v = torch.tanh(self.value_fc2(v))  # (batch, 1) in [-1, +1]

        return p, v
