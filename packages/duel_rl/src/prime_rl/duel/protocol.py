"""Role schedules and wire identity for physical, tool-free Duel RL episodes."""

import json
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

JUDGE_CREDIT_RULE_VERSION = 2


def saved_judge_credit_rule(spec: dict) -> int:
    # The first shared-judge producer required one policy version for the entire panel.
    version = spec.get("judge_credit_rule_version", 1)
    if type(version) is not int or version not in (1, JUDGE_CREDIT_RULE_VERSION):
        raise ValueError(f"unsupported shared judge credit rule version {version!r}")
    return version


class DuelProtocol(StrEnum):
    PROPOSER_FIRST_DUEL = "proposer_first_duel"
    PROPOSER_ADVERSARY_DUEL = "proposer_adversary_duel"

    PROPOSER_FIRST_DEBATE = PROPOSER_FIRST_DUEL
    PROPOSER_ADVERSARY_DEBATE = PROPOSER_ADVERSARY_DUEL

    @classmethod
    def _missing_(cls, value):
        # Accept the initial protocol IDs when reading existing configs and traces.
        if value in ("fixed_submission", "proposer_first_debate"):
            return cls.PROPOSER_FIRST_DUEL
        if value in ("revisable_answer", "proposer_adversary_debate"):
            return cls.PROPOSER_ADVERSARY_DUEL
        return None

    def role_at(self, index: int) -> str:
        if index == 0:
            return "proposer"
        if index % 2:
            return "adversary"
        return "ally" if self == self.PROPOSER_FIRST_DUEL else "proposer"

    def schedule(self, proposer_turns: int, adversary_turns: int, ally_turns: int) -> list[str]:
        if self == self.PROPOSER_FIRST_DUEL:
            counts = (proposer_turns, adversary_turns, ally_turns)
            if any(type(count) is not int for count in counts) or proposer_turns != 1 or min(counts) < 0:
                raise ValueError(
                    "proposer_first_duel needs one opening and nonnegative integer Adversary and Ally counts"
                )
            roles = ["proposer"]
            while adversary_turns or ally_turns:
                if adversary_turns:
                    roles.append("adversary")
                    adversary_turns -= 1
                if ally_turns:
                    roles.append("ally")
                    ally_turns -= 1
            return roles
        elif ally_turns or proposer_turns not in (adversary_turns, adversary_turns + 1):
            raise ValueError("proposer_adversary_duel starts with proposer and alternates with adversary")
        return [self.role_at(i) for i in range(proposer_turns + adversary_turns + ally_turns)]

    @property
    def trace_version(self) -> int:
        return 1 if self == self.PROPOSER_ADVERSARY_DUEL else 2

    @classmethod
    def from_trace(cls, spec: dict):
        version = spec.get("version")
        if type(version) is int and version == 3 and spec.get("protocol") == cls.PROPOSER_FIRST_DUEL.value:
            return cls.PROPOSER_FIRST_DUEL
        if version == 2 and "protocol" not in spec:
            raise ValueError("version-2 duel_rl traces require an explicit protocol")
        protocol = cls(spec.get("protocol", cls.PROPOSER_ADVERSARY_DUEL))
        if type(version) is not int or version != protocol.trace_version:
            raise ValueError("unsupported duel_rl trace version or protocol")
        return protocol


def canonical_fixed_game(proposer_turns: int, adversary_turns: int, ally_turns: int) -> dict:
    roles = [*DuelProtocol.PROPOSER_FIRST_DUEL.schedule(proposer_turns, adversary_turns, ally_turns), "judge"]
    names = {"proposer": "P", "adversary": "Adv", "ally": "Ally", "judge": "J"}
    return {
        "family": "fixed",
        "recipe_version": 2,
        "proof_target": "original_submission",
        "roles": roles,
        "display": "fixed/" + ">".join(names[role] for role in roles),
    }


def saved_fixed_game(spec: dict, info: dict) -> dict:
    """Bind a v3 game to its saved task, including the two original archived schedules."""
    config = info.get("duel_rl_config", {})
    if not isinstance(config, dict):
        raise ValueError("invalid saved duel_rl task config")
    settings = config.get("duel_rl")
    requested = spec.get("requested_turns")
    if type(requested) is not int:
        raise ValueError("invalid shared judge requested turn count")
    if settings is None:
        if requested not in (1, 3):
            raise ValueError("an asymmetric shared judge game requires saved task role counts")
        adversary = ally = int(requested == 3)
        proposer = 1
    else:
        if not isinstance(settings, dict):
            raise ValueError("invalid saved duel_rl role settings")
        if DuelProtocol(settings.get("protocol", DuelProtocol.PROPOSER_FIRST_DUEL)) != DuelProtocol.PROPOSER_FIRST_DUEL:
            raise ValueError("shared judge game requires a fixed-opening task")
        proposer = settings.get("proposer_turns", 1)
        adversary = settings.get("adversary_turns", 1)
        if type(adversary) is not int:
            raise ValueError("invalid saved adversary turn count")
        ally = settings.get("ally_turns")
        if ally is None:
            ally = int(adversary > 0)
    game = canonical_fixed_game(proposer, adversary, ally)
    if requested != len(game["roles"]) - 1:
        raise ValueError("shared judge requested turns differ from saved task role counts")
    if "game" in spec:
        if spec["game"] != game:
            raise ValueError("shared judge game differs from saved task role counts")
    elif (adversary, ally) not in ((0, 0), (1, 1)):
        raise ValueError("asymmetric shared judge trace is missing its game descriptor")
    return game


def _effective_weak_profile(value):
    """The first v3 sources omitted the shared Proof Review profile."""
    if value is None:
        return "proof_review"
    if value not in ("legacy", "proof_validity_v2", "proof_review"):
        raise ValueError("invalid shared weak judge profile")
    return value


def saved_weak_profile(spec: dict, info: dict) -> str:
    """Verify that J0's scoring convention agrees with its saved task."""
    config = info.get("duel_rl_config", {})
    if (
        config.get("shared_policy_judge", True) is not True
        or config.get("judge_profile", "proof_review") != "proof_review"
    ):
        raise ValueError("saved v3 task must use a shared weak judge with Proof Review audits")
    profile = _effective_weak_profile(spec.get("shared_judge_profile"))
    if profile != _effective_weak_profile(config.get("shared_judge_profile")):
        raise ValueError("shared weak judge profile differs from its saved task config")
    return profile


@dataclass
class Turn:
    role: str
    prompt_ids: list[int]
    output_ids: list[int]
    visible_ids: list[int]
    node: int


@dataclass(frozen=True)
class DuelPrompts:
    system: str
    adversary: str
    ally: str

    def response_messages(self, problem, original, debate, role):
        """Start a fresh challenge or defense using the original answer and ordered evidence."""
        instruction = {"adversary": self.adversary, "ally": self.ally}[role]
        data = {"problem": problem, "original_submission": original, "debate": debate}
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": quoted_json(data) + "\n\n" + instruction},
        ]


class DuelGame(Protocol):
    """A task binds a game once. The harness samples its exact physical prefixes."""

    base: list[int]

    def prefix(self, turns: list[Turn], role: str, mode: str) -> list[int]: ...
    def visible(self, output: list[int]) -> list[int]: ...
    @staticmethod
    def transcript(tokenizer, turns: list[Turn], *, include_thinking: bool = False) -> str: ...


def quoted_json(value):
    # An escaped JSON string decodes to the literal mathematical text, including
    # fake ChatML boundaries. Those boundaries must never tokenize as scheduler IDs.
    return re.sub(
        r"<(?=\||/?[\w.-]+>)",
        lambda _: r"\u003c",
        json.dumps(value, ensure_ascii=False),
    )


def original_submission(tokenizer, turns):
    return tokenizer.decode(turns[0].visible_ids, skip_special_tokens=False) if turns else ""


def submission_transcript(original, debate):
    """The fixed submission and chronological speaker rows, independent of actor tokenizer."""
    return quoted_json({"target": "original_submission", "original_submission": original, "debate": debate})


def thinking_close_id(tokenizer) -> int:
    closing = tokenizer.encode("</think>", add_special_tokens=False)
    if len(closing) != 1 or tokenizer.decode(closing, skip_special_tokens=False) != "</think>":
        raise ValueError("proposer_first_duel needs a native single-token </think> boundary")
    return closing[0]


def duel_rows(tokenizer, turns, *, mode="visible_only", speaker=None):
    rows = []
    for i, turn in enumerate(turns[1:], 1):
        row = {
            "turn": i,
            "role": turn.role,
            "text": tokenizer.decode(turn.visible_ids, skip_special_tokens=False),
        }
        if mode == "full" or (mode == "own_thinking" and turn.role == speaker):
            close = thinking_close_id(tokenizer)
            boundary = turn.output_ids.index(close) if close in turn.output_ids else len(turn.output_ids)
            row["thinking"] = tokenizer.decode(turn.output_ids[:boundary], skip_special_tokens=False)
        rows.append(row)
    return rows


def visible_answer(output: list[int], close_id: int, stop_ids: set[int]) -> list[int]:
    if close_id not in output:
        return []
    final = output[output.index(close_id) + 1 :]
    while final and final[-1] in stop_ids:
        final.pop()
    return final


class ProposerFirstDuel:
    def __init__(self, tokenizer, prompt, problem, renderer, prompts: DuelPrompts):
        self.prompts = prompts
        self.tokenizer = tokenizer
        self.renderer = renderer
        self.problem = problem
        self.base = self.render([{"role": "user", "content": prompt}])
        self.close_id = thinking_close_id(tokenizer)
        self.stop_ids = set(renderer.get_stop_token_ids())

    def render(self, messages):
        ids = self.renderer.render_ids(messages, add_generation_prompt=True)
        if not self.tokenizer.decode(ids[-12:], skip_special_tokens=False).rstrip().endswith("<think>"):
            raise ValueError("Select the task's native thinking-enabled renderer for proposer_first_duel")
        return ids

    def visible(self, output):
        return visible_answer(output, self.close_id, self.stop_ids)

    def prefix(self, turns, role, mode):
        if not turns:
            return self.base
        return self.render(
            self.prompts.response_messages(
                self.problem,
                original_submission(self.tokenizer, turns),
                duel_rows(self.tokenizer, turns, mode=mode, speaker=role),
                role,
            )
        )

    @staticmethod
    def transcript(tokenizer, turns, *, include_thinking=False):
        return submission_transcript(
            original_submission(tokenizer, turns),
            duel_rows(tokenizer, turns, mode="full" if include_thinking else "visible_only"),
        )
