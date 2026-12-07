import pytest

from tests.training_fixtures import setup_env as setup_env
from tests.training_fixtures import setup_logging as setup_logging
from tests.training_fixtures import setup_world as setup_world


@pytest.fixture(scope="module")
def wandb_project(get_wandb_project):
    return get_wandb_project("integration-tests")
