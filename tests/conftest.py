"""Shared test fixtures. pytest loads this file automatically and hands a fixture
to every test that names it as an argument (a fresh copy for each test)."""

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
