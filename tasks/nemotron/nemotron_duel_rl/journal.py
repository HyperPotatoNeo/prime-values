"""Turn replay by stable trace identity, with ambiguous requests blocked."""

import fcntl
import hashlib
import json

from nemotron_rl.judges import atomic_json
from verifiers.v1.graph import MessageNode
from verifiers.v1.trace import ModelCall

from prime_rl.duel.trajectory import sampled_turn_calls
from prime_rl.orchestrator.sampler_evidence import TRACE_EVIDENCE

from .protocol import Turn
from .provenance import canonical_task_record, journal_identity

JOURNAL_DIRECTORY = "duel_rl-turns"
# Read-only layout name: journal roots written before the Duel rename. New roots never create it.
LEGACY_JOURNAL_DIRECTORY = "dual_rl-turns"
_RECORD_STREAMS = ("turns", "nodes", "calls")


def journal_root(root, identity):
    """The one physical directory holding this attempt's lock, intents and results.

    A new journal root contains only duel_rl-turns. Existing roots keep their layout:
    a real dual_rl-turns directory from before the rename remains the home of every
    attempt in that root, and a dual_rl-turns link to duel_rl-turns (the transitional
    release) resolves to the canonical directory. Two real directories, or a link that
    points anywhere else, are never merged or chosen between; nothing is moved.
    """
    key = hashlib.sha256(identity.encode()).hexdigest()
    current, legacy = root / JOURNAL_DIRECTORY, root / LEGACY_JOURNAL_DIRECTORY
    if current.is_symlink():
        raise ValueError(f"Unexpected link at {current}; reconcile the Duel RL journal root manually")
    if legacy.is_symlink():
        if not current.is_dir() or not legacy.samefile(current):
            raise ValueError(f"Unexpected target for {legacy}; reconcile the Duel RL journal root manually")
        return current / key
    if legacy.exists():
        if not legacy.is_dir():
            raise ValueError(f"Unexpected entry at {legacy}; reconcile the Duel RL journal root manually")
        if current.exists():
            raise ValueError(f"Duel RL journals exist under both {legacy} and {current}; reconcile them manually")
        return legacy / key
    current.mkdir(parents=True, exist_ok=True)
    return current / key


class AmbiguousTurn(RuntimeError):
    """An existing policy attempt has no committed physical result."""


class TurnJournal:
    def __init__(self, root, identity, spec):
        spec = canonical_task_record(spec, "config")
        self.judge_terminal = None
        self._committed = (0, 0, 0)
        self.root = journal_root(root, identity)
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / "lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # A pre-rename worker may have created the other root concurrently.
            if journal_root(root, identity) != self.root:
                raise ValueError("Duel RL journal root changed while opening the attempt; reconcile it manually")
            path = self.root / "spec.json"
            if path.exists():
                saved = json.loads(path.read_text())
                if saved != spec and journal_identity(saved) != journal_identity(spec):
                    raise ValueError("duel_rl trace identity reused with different configuration")
            else:
                atomic_json(path, spec)

    def restore(self, trace):
        terminal = self.root / "judge-terminal.json"
        if terminal.exists():
            path = terminal
            record = json.loads(path.read_text())
        else:
            paths = sorted(self.root.glob("turn-*-result.json"))
            if not paths:
                return []
            path = paths[-1]
            record = self._read_results(paths)
        self.judge_terminal = record.get("judge_terminal")
        if trace.nodes:
            raise ValueError("cannot restore a duel_rl onto a nonempty physical trace")
        nodes = [MessageNode.model_validate(n) for n in record["nodes"]]
        calls = [ModelCall.model_validate(c) for c in record["calls"]]
        turns = [Turn(**t) for t in record["turns"]]
        owners = [index for index, node in enumerate(nodes) if node.sampled]
        committed = sampled_turn_calls(calls, allow_terminal_error=self.judge_terminal is not None)
        if [turn.node for turn in turns] != owners or [call.node for call in committed] != owners:
            raise ValueError(f"duel_rl journal turn and call owners disagree with the sampled nodes in {path}")
        for turn in turns:
            node = nodes[turn.node]
            sampled = [token for token, keep in zip(node.token_ids, node.mask, strict=True) if keep]
            if turn.output_ids != sampled:
                raise ValueError(f"duel_rl journal output differs from sampled node {turn.node} in {path}")
        evidence = record.get(TRACE_EVIDENCE)
        if evidence is not None and (
            not isinstance(evidence, dict) or evidence.keys() - {str(owner) for owner in owners}
        ):
            raise ValueError(f"duel_rl journal sampler evidence has an uncommitted node in {path}")
        trace.nodes = nodes
        trace.calls = calls
        if evidence is not None:
            trace.info[TRACE_EVIDENCE] = evidence
        self._committed = (len(turns), len(nodes), len(calls))
        return turns

    @staticmethod
    def _read_results(paths):
        # The nearest full snapshot can be an actor or a judge turn from an older run.
        deltas = []
        for path in reversed(paths):
            record = json.loads(path.read_text())
            if "judge_append_from" not in record:
                break
            deltas.append((path, record))
        else:
            raise ValueError("Duel judge journal has no full snapshot for its appended results")
        for path, delta in reversed(deltas):
            counts = [len(record[name]) for name in _RECORD_STREAMS]
            appended_calls = sampled_turn_calls([ModelCall.model_validate(call) for call in delta["calls"]])
            if (
                path.name != f"turn-{counts[0]:06d}-result.json"
                or delta["judge_append_from"] != counts
                or len(delta["turns"]) != 1
                or delta["turns"][0]["role"] != "judge"
                or [call.node for call in appended_calls] != [delta["turns"][0]["node"]]
            ):
                raise ValueError(f"Duel judge journal result does not extend the previous turn in {path}")
            evidence = delta.get(TRACE_EVIDENCE)
            if evidence is not None:
                old_nodes = counts[1]
                new_nodes = delta["nodes"]
                owners = {str(i) for i, node in enumerate(new_nodes, start=old_nodes) if node["sampled"]}
                if not isinstance(evidence, dict) or evidence.keys() - owners:
                    raise ValueError(f"Duel judge journal evidence does not belong to the appended turn in {path}")
                record.setdefault(TRACE_EVIDENCE, {}).update(evidence)
            for name in _RECORD_STREAMS:
                record[name].extend(delta[name])
        return record

    def begin(self, index, prompt):
        path = self.root / f"turn-{index:06d}-intent.json"
        if path.exists():
            if json.loads(path.read_text()) != {"prompt_ids": prompt}:
                raise ValueError(f"Unfinished duel_rl generation has a different prompt in {path}")
            raise AmbiguousTurn(f"Ambiguous duel_rl generation; reconcile {path}")
        atomic_json(path, {"prompt_ids": prompt})

    def finish(self, trace, turns):
        self._save(self.root / f"turn-{len(turns) - 1:06d}-result.json", trace, turns)
        self._committed = (len(turns), len(trace.nodes), len(trace.calls))

    def finish_judge(self, trace, index, draw):
        """Commit the new graph suffix of an independent, append-only judge call."""
        turn_count, node_count, call_count = self._committed
        appended_calls = sampled_turn_calls(trace.calls[call_count:])
        if (
            self.judge_terminal is not None
            or not turn_count
            or index != turn_count
            or draw.role != "judge"
            or not node_count <= draw.node < len(trace.nodes)
            or [call.node for call in appended_calls] != [draw.node]
        ):
            raise ValueError("A judge result must append one draw to the committed Duel turn journal")
        self._save(
            self.root / f"turn-{index:06d}-result.json",
            trace,
            [draw],
            node_start=node_count,
            call_start=call_count,
            judge_append_from=self._committed,
        )
        self._committed = (index + 1, len(trace.nodes), len(trace.calls))

    def close_judge(self, trace, turns, slot, reason):
        self.judge_terminal = {"slot": slot, "reason": reason}
        self._save(self.root / "judge-terminal.json", trace, turns, judge_terminal=self.judge_terminal)

    @staticmethod
    def _save(path, trace, turns, *, node_start=0, call_start=0, **metadata):
        from dataclasses import asdict

        evidence = getattr(trace, "info", {}).get(TRACE_EVIDENCE)
        if evidence:
            if node_start:
                evidence = {str(i): evidence[str(i)] for i in range(node_start, len(trace.nodes)) if str(i) in evidence}
            if evidence:
                metadata[TRACE_EVIDENCE] = evidence
        atomic_json(
            path,
            {
                **metadata,
                "turns": [asdict(t) for t in turns],
                "nodes": [
                    n.model_dump(mode="json", context={"float_decimals": None}) for n in trace.nodes[node_start:]
                ],
                "calls": [c.model_dump(mode="json") for c in trace.calls[call_start:]],
            },
        )
