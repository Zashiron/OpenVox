"""Constrained command recognition separate from authorization.

Recognition never authorizes or executes actions: it classifies an STT
``FinalResult`` into ``"command"``, ``"needs_confirmation"``, ``"uncertain"``,
or ``"conversation"`` with explicit confidence metrics so downstream robotics
or safety layers can make authorization decisions.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from openvox.stt.events import FinalResult

_PUNCT = re.compile(r"[^\w\s]+")


def _normalize(text: str) -> str:
    return " ".join(_PUNCT.sub(" ", text.lower()).split())


@dataclass(frozen=True)
class CommandSpec:
    command_id: str
    phrases: tuple[str, ...]
    min_confidence: float = 0.75
    require_confirmation: bool = False


@dataclass(frozen=True)
class CommandMatch:
    status: str                  # "command" | "needs_confirmation" | "uncertain" | "conversation"
    command_id: str | None = None
    matched_phrase: str | None = None
    confidence: float = 0.0
    requires_confirmation: bool = False
    authorized: bool = False     # always False: OpenVox recognizes, never authorizes
    transcript: str = ""


class CommandRecognizer:
    def __init__(self, commands: list[CommandSpec], *,
                 uncertain_floor: float = 0.45,
                 max_no_speech_prob: float = 0.6) -> None:
        self._commands = list(commands)
        self._uncertain_floor = uncertain_floor
        self._max_no_speech_prob = max_no_speech_prob
        self._table: list[tuple[str, CommandSpec]] = []
        for cmd in self._commands:
            for phrase in cmd.phrases:
                norm = _normalize(phrase)
                if norm:
                    self._table.append((norm, cmd))

    def match(self, result: FinalResult | str) -> CommandMatch:
        if isinstance(result, str):
            text = result
            words = []
            no_sp = None
        else:
            text = result.text
            words = result.words
            no_sp = result.no_speech_prob

        norm = _normalize(text)
        if not norm:
            return CommandMatch(status="conversation", confidence=0.0, transcript=text)

        word_conf = (sum(w.probability for w in words) / len(words)) if words else 1.0
        if no_sp is not None and no_sp > self._max_no_speech_prob:
            word_conf *= max(0.0, 1.0 - no_sp)

        for phrase, spec in self._table:
            if norm == phrase:
                if word_conf < self._uncertain_floor:
                    return CommandMatch(
                        status="uncertain",
                        command_id=spec.command_id,
                        matched_phrase=phrase,
                        confidence=float(word_conf),
                        requires_confirmation=True,
                        transcript=text,
                    )
                needs_confirm = spec.require_confirmation or word_conf < spec.min_confidence
                return CommandMatch(
                    status="needs_confirmation" if needs_confirm else "command",
                    command_id=spec.command_id,
                    matched_phrase=phrase,
                    confidence=float(word_conf),
                    requires_confirmation=needs_confirm,
                    transcript=text,
                )

        return CommandMatch(status="conversation", confidence=float(word_conf), transcript=text)
