import base64
import json
import struct
from types import SimpleNamespace

import pytest
import verifiers.v1 as vf
from nemotron_duel_rl.journal import TurnJournal
from nemotron_duel_rl.protocol import Turn

from prime_rl.orchestrator.sampler_evidence import TRACE_EVIDENCE
from prime_rl.orchestrator.sampler_targets import read_node_evidence
from prime_rl.utils.replay_files import replay_key


def _trace():
    return SimpleNamespace(nodes=[], calls=[], info={"unrelated": True})


def _node(trace, role, token, parent=None, *, evidence=True):
    owner = len(trace.nodes)
    sampled = parent is not None
    message = vf.AssistantMessage(content=role) if sampled else vf.UserMessage(content=role)
    trace.nodes.append(
        vf.MessageNode(
            parent=parent,
            message=message,
            token_ids=[token],
            mask=[sampled],
            sampled=sampled,
            logprobs=[-0.4] if sampled else [],
        )
    )
    if not sampled:
        return owner
    trace.calls.append(vf.ModelCall(node=owner, finish_reason="stop", sampling=vf.SamplingConfig(temperature=1)))
    if evidence:
        trace.info.setdefault(TRACE_EVIDENCE, {})[str(owner)] = {
            "request_id": f"request-{owner}",
            "replay_key": replay_key("0" * 32, f"{owner:032x}"),
            "sampler_head": {
                "shape": [1, 1],
                "ids": base64.b64encode(struct.pack("<i", token)).decode(),
                "logprobs": base64.b64encode(struct.pack("<f", -0.4)).decode(),
            },
        }
    return Turn(role, trace.nodes[parent].token_ids, [token], [token], owner)


def test_legacy_snapshot_and_new_judge_delta_keep_original_sampler_evidence(tmp_path):
    trace = _trace()
    journal = TurnJournal(tmp_path, "panel", {})
    proposer_prompt = _node(trace, "proposer prompt", 11)
    proposer = _node(trace, "proposer", 12, proposer_prompt)
    journal.begin(0, proposer.prompt_ids)
    journal.finish(trace, [proposer])
    judge_prompt = _node(trace, "judge prompt", 21)
    first = _node(trace, "judge", 22, judge_prompt)
    journal.begin(1, first.prompt_ids)
    # Older versions wrote a full snapshot for the judge. It can form the new delta's base.
    journal.finish(trace, [proposer, first])
    previous = journal.root / "turn-000001-result.json"
    original_bytes = previous.read_bytes()

    journal = TurnJournal(tmp_path, "panel", {})
    restored = _trace()
    assert journal.restore(restored) == [proposer, first]
    journal.begin(2, restored.nodes[judge_prompt].token_ids)
    restored.calls.append(vf.ModelCall(error=vf.Error(type="Retry", message="ownerless failed exchange")))
    second = _node(restored, "judge", 23, judge_prompt)
    journal.finish_judge(restored, 2, second)
    delta = json.loads((journal.root / "turn-000002-result.json").read_text())
    assert delta["judge_append_from"] == [2, 4, 2]
    assert len(delta["nodes"]) == len(delta["turns"]) == 1
    assert len(delta["calls"]) == 2 and delta["calls"][0]["node"] is None
    assert list(delta[TRACE_EVIDENCE]) == ["4"]
    assert previous.read_bytes() == original_bytes

    fresh = _trace()
    assert TurnJournal(tmp_path, "panel", {}).restore(fresh) == [proposer, first, second]
    assert fresh.nodes == restored.nodes and fresh.calls == restored.calls
    assert fresh.info == restored.info

    # The native call is recorded, but its HTTP reply was lost. A terminal snapshot
    # retains that draw without leaving it eligible for a repeat call.
    third = _node(fresh, "judge", 24, judge_prompt)
    journal.begin(3, third.prompt_ids)
    all_turns = [proposer, first, second, third]
    journal.close_judge(fresh, all_turns, slot=2, reason="APIConnectionError")
    replay = TurnJournal(tmp_path, "panel", {})
    final = _trace()
    assert replay.restore(final) == all_turns
    assert replay.judge_terminal == {"slot": 2, "reason": "APIConnectionError"}
    assert final.info == fresh.info
    decoded = read_node_evidence(final, width=1, replay=True)
    for draw in all_turns:
        (head,), key = decoded[id(final.nodes[draw.node])]
        assert struct.unpack("<i", head.ids) == tuple(draw.output_ids)
        assert key == replay_key("0" * 32, f"{draw.node:032x}")


@pytest.mark.parametrize("corruption", ["missing", "renamed", "wrong_offset"])
def test_delta_replay_rejects_invalid_chain(tmp_path, corruption):
    trace = _trace()
    journal = TurnJournal(tmp_path, "panel", {})
    prompt = _node(trace, "prompt", 11)
    proposer = _node(trace, "proposer", 12, prompt, evidence=False)
    journal.finish(trace, [proposer])
    fresh = _trace()
    assert journal.restore(fresh) == [proposer]
    assert TRACE_EVIDENCE not in fresh.info

    judge_prompt = _node(trace, "judge prompt", 21)
    for slot in range(1, 3):
        draw = _node(trace, "judge", 22 + slot, judge_prompt, evidence=False)
        journal.finish_judge(trace, slot, draw)
    predecessor = journal.root / "turn-000001-result.json"
    if corruption == "missing":
        predecessor.unlink()
    elif corruption == "renamed":
        (journal.root / "turn-000002-result.json").rename(journal.root / "turn-000003-result.json")
    else:
        record = json.loads(predecessor.read_text())
        record["judge_append_from"][1] += 1
        predecessor.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="does not extend the previous turn"):
        TurnJournal(tmp_path, "panel", {}).restore(_trace())
