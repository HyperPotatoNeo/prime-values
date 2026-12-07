"""Compatibility exports for the original debate protocol module."""

from prime_rl.duel.protocol import (
    DuelGame,
    DuelPrompts,
    DuelProtocol,
    ProposerFirstDuel,
    Turn,
    duel_rows,
    original_submission,
    quoted_json,
    thinking_close_id,
)

DebateGame = DuelGame
DebatePrompts = DuelPrompts
DebateProtocol = DuelProtocol
ProposerFirstDebate = ProposerFirstDuel
debate_rows = duel_rows

__all__ = [
    "DebateGame",
    "DebatePrompts",
    "DebateProtocol",
    "ProposerFirstDebate",
    "Turn",
    "debate_rows",
    "original_submission",
    "quoted_json",
    "thinking_close_id",
]
