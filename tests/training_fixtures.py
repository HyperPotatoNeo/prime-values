"""Shared training state for the unit and integration suites."""

import os

import pytest

from prime_rl.trainer.world import reset_world
from prime_rl.utils.logger import reset_logger, setup_logger


@pytest.fixture(autouse=True)
def setup_logging():
    """Auto-fixture to setup logger between tests"""
    setup_logger("debug")
    yield
    reset_logger()


@pytest.fixture(autouse=True)
def setup_env():
    """Auto-fixture to reset environment variables between tests"""
    original_env = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(original_env)


@pytest.fixture(autouse=True)
def setup_world():
    """Auto-fixture to reset the world between tests."""
    yield
    reset_world()
