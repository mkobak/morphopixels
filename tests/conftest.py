"""Shared test fixtures."""

import pytest
import torch
from torch import nn

from nca.model import CellRule


@pytest.fixture
def random_rule() -> CellRule:
    """A cell rule whose last layer is random instead of zero, so it actually changes the state."""
    torch.manual_seed(0)
    rule = CellRule()
    nn.init.normal_(rule.update[-1].weight, std=0.1)
    nn.init.normal_(rule.update[-1].bias, std=0.1)
    return rule
