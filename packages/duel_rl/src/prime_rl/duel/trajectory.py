"""Versioned physical-token contract for the opt-in duel_rl producer.

This admits no semantic edges or multi-trace episodes. Each sampled node is
owned by one turn; copied earlier text is an unsampled physical prefix.
"""

from types import SimpleNamespace

from prime_rl.duel.protocol import DuelProtocol, saved_fixed_game
from prime_rl.duel.wire import canonical_duel_fields


def sampled_turn_calls(calls, *, allow_terminal_error=False):
    """Read completed sequential turns, retaining uncommitted retry attempts on the trace."""
    if calls and calls[-1].error is not None and not allow_terminal_error:
        raise ValueError("duel_rl exchange history ends without a successful sampled call")
    sampled = []
    for call in calls:
        if call.node is None and call.error is not None:
            continue
        if call.node is None or call.error is not None:
            raise ValueError("duel_rl sampled call must have a physical owner and no error")
        sampled.append(call)
    return sampled


def duel_rl_roles(trace, *, actor_positions=None):
    spec = canonical_duel_fields(trace.info).get("prime_rl_duel_rl")
    if not isinstance(spec, dict):
        raise ValueError("duel_rl requires versioned trace metadata")
    protocol = DuelProtocol.from_trace(spec)
    if type(spec.get("resolved")) is not bool:
        raise ValueError("duel_rl resolved status must be explicit")
    if spec.get("history_mode") not in {"full", "visible_only", "own_thinking"}:
        raise ValueError("invalid duel_rl history mode")
    if trace.tools or any(n.tools or n.semantic_parents or getattr(n.message, "tool_calls", None) for n in trace.nodes):
        raise ValueError("duel_rl supports physical text-only, tool-free trajectories")
    turns = spec.get("turns", [])
    if not turns and actor_positions is None:
        raise ValueError("duel_rl has no proposer turn")
    sampled = [i for i, n in enumerate(trace.nodes) if n.sampled]
    draws = spec["judge_draws"] if spec["version"] == 3 else []
    if [t.get("node") for t in (*turns, *draws)] != sampled:
        raise ValueError("every duel_rl sampled node must have exactly one ordered turn owner")
    planned_roles = None
    if protocol == DuelProtocol.PROPOSER_FIRST_DUEL:
        requested = spec.get("requested_turns")
        minimum_turns = 1 if spec["version"] == 3 else 2
        if type(requested) is not int or requested < minimum_turns or len(turns) > requested:
            raise ValueError("invalid proposer_first_duel requested turn count")
        if (
            actor_positions is None
            and (spec["resolved"] or spec.get("weak_score") is not None)
            and (len(turns) != requested or spec.get("overflow"))
        ):
            raise ValueError("an incomplete proposer_first_duel episode cannot have a resolved reward")
        if spec["version"] == 3:
            planned_roles = saved_fixed_game(spec, trace.info)["roles"][:-1]
    if any(any(n.mask) or n.logprobs for n in trace.nodes if not n.sampled):
        raise ValueError("duel_rl context cannot own sampled tokens or behavior logprobs")
    roles = {}
    positions = range(len(turns)) if actor_positions is None else actor_positions
    for i, turn in zip(positions, turns, strict=True):
        role = planned_roles[i] if planned_roles is not None else protocol.role_at(i)
        if turn.get("role") != role:
            raise ValueError("duel_rl turn role differs from the declared schedule")
        node = trace.nodes[turn["node"]]
        if len(node.mask) != len(node.token_ids) or not any(node.mask) or len(node.logprobs) != sum(node.mask):
            raise ValueError("duel_rl requires exact sampled tokens and behavior logprobs")
        roles[id(node)] = role
    for draw in draws:
        roles[id(trace.nodes[draw["node"]])] = "judge"
    return roles


def validate_physical_turn(trace, turn):
    """Match one scheduler turn to the physical path ending at its sampled node."""
    node = trace.nodes[turn.node]
    if not node.sampled or not turn.output_ids or turn.output_ids != node.token_ids or not all(node.mask):
        raise ValueError("duel_rl transcript output differs from the physical sampled node")
    ancestry = []
    index = turn.node
    while (parent := trace.nodes[index].parent) is not None:
        if not 0 <= parent < index:
            raise ValueError("duel_rl sampled node has invalid physical ancestry")
        index = parent
        ancestry.append(trace.nodes[index].token_ids)
    if turn.prompt_ids != [token for span in reversed(ancestry) for token in span]:
        raise ValueError("duel_rl transcript does not match the exact physical prefix of the sampled node")


def _validate_turn_calls(trace):
    # Some legacy wire records omit the call list. With recorded exchanges,
    # each sampled node must have one successful owner in generation order.
    if trace.calls:
        calls = sampled_turn_calls(trace.calls)
        if [call.node for call in calls] != [i for i, node in enumerate(trace.nodes) if node.sampled]:
            raise ValueError("duel_rl call has no unique physical sampled owner")


def append_only(trace, turns):
    """Validate recorded call ownership before collapsing a full-history game in place."""
    _validate_turn_calls(trace)
    _collapse_history(trace, turns)


def _collapse_history(trace, turns):
    """Sampled nodes retain their ids/logprobs/version spans. New context nodes
    contain only the scheduler's delta tokens; copied history is not trained.
    """
    from verifiers.v1.graph import MessageNode
    from verifiers.v1.types import UserMessage

    roles = duel_rl_roles(trace)
    sampled = [i for i, node in enumerate(trace.nodes) if node.sampled]
    if [turn.node for turn in turns] != sampled:
        raise ValueError("duel_rl transcript must identify each original sampled node in order")
    nodes, previous, parent, remap = [], [], None, {}
    for turn in turns:
        prompt = turn.prompt_ids
        if prompt[: len(previous)] != previous:
            raise ValueError("full duel_rl history is not an exact physical prefix")
        original = trace.nodes[turn.node]
        if getattr(turn, "role", roles[id(original)]) != roles[id(original)]:
            raise ValueError("duel_rl transcript role disagrees with its sampled node")
        validate_physical_turn(trace, turn)
        delta = prompt[len(previous) :]
        if delta:
            nodes.append(
                MessageNode(
                    parent=parent,
                    message=UserMessage(content="[duel_rl scheduler]"),
                    token_ids=delta,
                    mask=[False] * len(delta),
                )
            )
            parent = len(nodes) - 1
        node = original.model_copy(deep=True)
        node.parent = parent
        node.renderer_token_ids = None
        nodes.append(node)
        remap[turn.node] = len(nodes) - 1
        parent = len(nodes) - 1
        previous = prompt + turn.output_ids
    for call in trace.calls:
        if call.node is not None:
            call.node = remap[call.node]
    trace.nodes = nodes
    for turn in turns:
        turn.node = remap[turn.node]


def prepare_training_trace(trace):
    """Validate role ownership and turn the legacy full-history game into one causal branch."""
    spec = trace.info["prime_rl_duel_rl"]
    if spec.get("version") == 3:
        from prime_rl.duel.shared_judge import project_shared_trace

        return project_shared_trace(trace)
    duel_rl_roles(trace)
    _validate_turn_calls(trace)
    if spec["history_mode"] != "full" or DuelProtocol.from_trace(spec) != DuelProtocol.PROPOSER_ADVERSARY_DUEL:
        return trace

    trace = trace.model_copy(deep=True)
    turns = [SimpleNamespace(**turn) for turn in trace.info["duel_rl_transcript"]]
    _collapse_history(trace, turns)
    for rows in (trace.info["prime_rl_duel_rl"]["turns"], trace.info["duel_rl_transcript"]):
        for row, turn in zip(rows, turns, strict=True):
            row["node"] = turn.node
    duel_rl_roles(trace)
    return trace


def project_turn_graph(trace, actors, draws, *, selected_actors=False):
    """Retain exactly the physical ancestry needed by these sampled action owners."""
    from prime_rl.orchestrator.sampler_evidence import TRACE_EVIDENCE

    owners = {row["node"] for row in (*actors, *draws)}
    retained = set()
    for index in owners:
        while index is not None and index not in retained:
            retained.add(index)
            index = trace.nodes[index].parent
    remap = {old: new for new, old in enumerate(sorted(retained))}
    nodes = []
    for i in remap:
        node = trace.nodes[i]
        update = {"parent": remap.get(node.parent)}
        if selected_actors and node.sampled and i not in owners:
            # Earlier actions on a causal chain become ordinary physical context.
            update.update(sampled=False, mask=[False] * len(node.token_ids), logprobs=[], weight_versions=[])
        nodes.append(node.model_copy(update=update))
    calls = [call.model_copy(update={"node": remap[call.node]}) for call in trace.calls if call.node in owners]

    def remap_owners(records):
        return [{**row, "node": remap[row["node"]]} for row in records]

    spec = {**trace.info["prime_rl_duel_rl"], "turns": remap_owners(actors)}
    if spec["version"] == 3:
        spec["judge_draws"] = remap_owners(draws)
    info = {**trace.info, "prime_rl_duel_rl": spec}
    if "duel_rl_transcript" in info:
        info["duel_rl_transcript"] = remap_owners([row for row in info["duel_rl_transcript"] if row["node"] in owners])
    if TRACE_EVIDENCE in info:
        evidence = info[TRACE_EVIDENCE]
        info[TRACE_EVIDENCE] = {str(remap[i]): evidence[str(i)] for i in owners if str(i) in evidence}
    return trace.model_copy(update={"nodes": nodes, "calls": calls, "info": info})


def select_training_turns(rollout, selectors, *, value_enabled=False):
    """Project the validated generation trace before materializing actor or value rows."""
    import verifiers.v1 as vf

    source = rollout.source_physical_trace or rollout
    source_info = canonical_duel_fields(source.info)
    source_spec = source_info["prime_rl_duel_rl"]
    turns = source_spec["turns"]
    requested = source_spec.get("requested_turns")
    if requested is None and source_spec["resolved"]:
        # A completed historical v1 trace can omit its requested turn count.
        requested = len(turns)
    if requested is not None:
        protocol = DuelProtocol.from_trace(source_spec)
        if source_spec["version"] == 3:
            roles = saved_fixed_game(source_spec, source_info)["roles"][:-1]
        else:
            # v1/v2 alternate after the opening; their first three turns cover every role.
            roles = {protocol.role_at(i) for i in range(min(requested, 3))}
        for selector in selectors:
            missing = selector > requested if isinstance(selector, int) else selector not in roles
            if missing:
                raise ValueError(f"trainable_turns selector absent from this Duel game: {selector!r}")
    positions = tuple(i for i, row in enumerate(turns) if row["role"] in selectors or i + 1 in selectors)
    if rollout.duel_actor_positions is not None:
        if positions != rollout.duel_actor_positions:
            raise ValueError("Cannot change trainable_turns on an already projected Duel rollout")
        return
    # Recheck the complete owner schedule before interpreting a subset. Direct
    # sink callers receive the same validation as the normal episode projection.
    duel_rl_roles(rollout)
    rollout.info = canonical_duel_fields(rollout.info)
    spec = rollout.info["prime_rl_duel_rl"]
    projection = project_turn_graph(
        rollout, [spec["turns"][i] for i in positions], spec.get("judge_draws", []), selected_actors=True
    )
    if rollout.source_physical_trace is None:
        rollout.source_physical_trace = vf.WireTrace.model_construct(
            **{name: getattr(rollout, name) for name in vf.WireTrace.model_fields}
        )
    if value_enabled and spec["version"] == 1 and spec["history_mode"] == "full":
        # The raw archive has separate prefixes; the value learner needs the
        # already-normalized full game. Keep its buffers without owning a Rollout.
        rollout.duel_value_peer_graph = {"nodes": rollout.nodes, "calls": rollout.calls, "info": rollout.info}
    rollout.nodes, rollout.calls, rollout.info = projection.nodes, projection.calls, projection.info
    rollout.duel_actor_positions = positions
