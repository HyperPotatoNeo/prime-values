"""Check ordinary training imports in a process where no extension is preloaded."""

import subprocess
import sys


def test_ordinary_grpo_does_not_load_duel_or_nemotron():
    subprocess.run([sys.executable, __file__], check=True)


if __name__ == "__main__":
    sys.modules.update(dict.fromkeys(("prime_rl.duel", "nemotron_rl", "nemotron_duel_rl")))

    import verifiers.v1 as vf

    import prime_rl.orchestrator.train_sink  # noqa: F401 - load the normal training consumer
    from prime_rl.configs.algorithm import GRPOAlgoConfig
    from prime_rl.orchestrator.algo import GRPOAlgorithm, build_algorithm
    from prime_rl.orchestrator.episodes import from_episode
    from prime_rl.orchestrator.value_context import value_context_renderer

    assert isinstance(build_algorithm(GRPOAlgoConfig(), policy_pool=None), GRPOAlgorithm)
    task = vf.TraceTask(type="custom", data=vf.WireTaskData(idx=7))
    trace = vf.WireTrace(task=task, agent={"config": {}, "trainable": True}, ok=True)
    rollout = from_episode(vf.WireEpisode(task=task, traces=[trace], ok=True))
    assert rollout.task.data.idx == 7
    renderer = object()
    assert value_context_renderer(renderer) is renderer
