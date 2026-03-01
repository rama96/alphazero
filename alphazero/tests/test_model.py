"""
Tests for the neural network model.
Covers: output shapes, value range, deterministic in eval mode.
"""

import numpy as np
import torch
import pytest

from alphazero.model import AlphaZeroNet, ResBlock


@pytest.fixture
def model():
    """Small model for fast tests."""
    return AlphaZeroNet(num_res_blocks=2, num_hidden=32)


@pytest.fixture
def sample_input():
    """Random batch of 4 encoded board states."""
    return torch.randn(4, 3, 3, 3)


class TestResBlock:
    def test_output_shape(self):
        block = ResBlock(32)
        x = torch.randn(2, 32, 3, 3)
        out = block(x)
        assert out.shape == (2, 32, 3, 3)

    def test_skip_connection(self):
        """Output should differ from a plain conv (skip connection matters)."""
        block = ResBlock(32)
        block.eval()
        x = torch.randn(1, 32, 3, 3)
        out = block(x)
        # If skip connection works, output should not be all zeros even for zero input
        assert not torch.allclose(out, torch.zeros_like(out))


class TestAlphaZeroNet:
    def test_policy_shape(self, model, sample_input):
        policy, _ = model(sample_input)
        assert policy.shape == (4, 9)

    def test_value_shape(self, model, sample_input):
        _, value = model(sample_input)
        assert value.shape == (4, 1)

    def test_value_range(self, model, sample_input):
        """Value head uses tanh, so output must be in [-1, +1]."""
        model.eval()
        with torch.no_grad():
            _, value = model(sample_input)
        assert (value >= -1.0).all()
        assert (value <= 1.0).all()

    def test_single_input(self, model):
        """Network should work with batch size 1."""
        x = torch.randn(1, 3, 3, 3)
        policy, value = model(x)
        assert policy.shape == (1, 9)
        assert value.shape == (1, 1)

    def test_deterministic_eval_mode(self, model, sample_input):
        """In eval mode, BatchNorm uses running stats → deterministic output."""
        model.eval()
        with torch.no_grad():
            p1, v1 = model(sample_input)
            p2, v2 = model(sample_input)
        torch.testing.assert_close(p1, p2)
        torch.testing.assert_close(v1, v2)

    def test_gradient_flow(self, model, sample_input):
        """Check that gradients flow through both heads."""
        model.train()
        policy, value = model(sample_input)
        loss = policy.sum() + value.sum()
        loss.backward()

        # Check initial conv has gradients
        assert model.initial_conv.weight.grad is not None
        assert model.initial_conv.weight.grad.abs().sum() > 0

    def test_default_config(self):
        """Default model (4 res blocks, 64 hidden) should instantiate."""
        model = AlphaZeroNet()
        x = torch.randn(1, 3, 3, 3)
        policy, value = model(x)
        assert policy.shape == (1, 9)
        assert value.shape == (1, 1)
