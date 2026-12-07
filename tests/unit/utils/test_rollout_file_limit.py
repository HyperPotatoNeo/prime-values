import resource
from unittest.mock import patch

import pytest

from prime_rl.utils.process import prepare_rollout_file_limit


@pytest.mark.parametrize(
    ("soft", "hard", "expected"),
    [
        (1_024, 524_288, 65_536),
        (1_024, 4_096, 4_096),
        (1_024, resource.RLIM_INFINITY, 65_536),
        (70_000, 100_000, 70_000),
        (resource.RLIM_INFINITY, resource.RLIM_INFINITY, resource.RLIM_INFINITY),
    ],
)
def test_rollout_file_limit_respects_existing_limits(soft: int, hard: int, expected: int):
    with (
        patch.object(resource, "getrlimit", return_value=(soft, hard)),
        patch.object(resource, "setrlimit") as set_limit,
    ):
        assert prepare_rollout_file_limit() == expected

    if expected == soft:
        set_limit.assert_not_called()
    else:
        set_limit.assert_called_once_with(resource.RLIMIT_NOFILE, (expected, hard))


def test_rollout_file_limit_reports_existing_capacity_if_raise_fails():
    with (
        patch.object(resource, "getrlimit", return_value=(1_024, 100_000)),
        patch.object(resource, "setrlimit", side_effect=OSError("denied")),
    ):
        assert prepare_rollout_file_limit() == 1_024
