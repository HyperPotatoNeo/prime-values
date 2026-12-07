"""Keep opted-in sampler evidence through the pinned renderer and native turn commit.

The renderer returns only sampled likelihoods to Verifiers. Its raw HTTP parser still
sees the complete choice, and PendingTurn.commit receives the same response ID after
the native interception server accepts that call. Both run in one request task.
"""

from contextvars import ContextVar
from functools import wraps

TRACE_EVIDENCE = "prime_rl_sampler_evidence"


def install_sampler_evidence_bridge() -> None:
    from renderers import client
    from verifiers.v1.graph import PendingTurn

    if getattr(PendingTurn.commit, "_prime_rl_sampler_evidence", False):
        return

    pending = ContextVar("prime_rl_sampler_evidence", default=None)
    parse = client.parse_generate_response
    commit = PendingTurn.commit

    @wraps(parse)
    def parse_with_evidence(raw):
        # A retry that fails to parse must never reuse an earlier exchange.
        pending.set(None)
        data = parse(raw)
        choices = data.get("choices") or []
        if len(choices) == 1:
            choice = choices[0]
            evidence = {name: choice[name] for name in ("sampler_head", "replay_key") if choice.get(name) is not None}
            if evidence:
                request_id = data.get("request_id")
                prompt, completion = data.get("prompt_token_ids"), choice.get("token_ids")
                if not request_id or not isinstance(prompt, list) or not isinstance(completion, list):
                    raise ValueError("Sampler evidence requires the physical request ID, prompt and completion")
                pending.set((request_id, prompt, completion, evidence))
        return data

    @wraps(commit)
    def commit_with_evidence(turn, response):
        captured = pending.get()
        pending.set(None)
        if captured is None:
            return commit(turn, response)
        request_id, prompt, completion, evidence = captured
        tokens = response.tokens
        if (
            request_id != response.id
            or tokens is None
            or prompt != tokens.prompt_ids
            or completion != tokens.completion_ids
        ):
            raise ValueError("Sampler evidence does not match the accepted physical response")
        node_id = commit(turn, response)
        node = turn.trace.nodes[node_id]
        # A node includes generation scaffold. Recover the exact physical path, including
        # any reused prefix, so a rewritten or truncated graph cannot acquire this evidence.
        path = [node]
        while path[-1].parent is not None:
            path.append(turn.trace.nodes[path[-1].parent])
        if (
            not node.sampled
            or [tok for tok, keep in zip(node.token_ids, node.mask, strict=True) if keep] != completion
            or [tok for part in reversed(path) for tok in part.token_ids] != prompt + completion
        ):
            raise ValueError("Sampler evidence does not match the committed physical token path")
        turn.trace.info.setdefault(TRACE_EVIDENCE, {})[str(node_id)] = {"request_id": request_id, **evidence}
        return node_id

    commit_with_evidence._prime_rl_sampler_evidence = True
    client.parse_generate_response = parse_with_evidence
    PendingTurn.commit = commit_with_evidence
