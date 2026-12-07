"""Shared role schedules, prompt rendering and physical-token contracts for Duel RL."""

from prime_rl.duel.proposer_adversary import ProposerAdversaryDuel
from prime_rl.duel.protocol import DuelGame, DuelPrompts, DuelProtocol, ProposerFirstDuel, Turn
from prime_rl.duel.trajectory import append_only, duel_rl_roles

__all__ = [
    "DuelGame",
    "DuelPrompts",
    "DuelProtocol",
    "ProposerAdversaryDuel",
    "ProposerFirstDuel",
    "Turn",
    "append_only",
    "duel_rl_roles",
]
