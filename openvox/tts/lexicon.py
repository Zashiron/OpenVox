"""Custom pronunciation lexicon for domain names, acronyms, and technical terms."""
from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping


class PronunciationLexicon:
    """Maps words or acronyms to respelled pronunciations before synthesis."""

    def __init__(self, entries: Mapping[str, str] | None = None) -> None:
        self._entries: dict[str, str] = {}
        self._pattern: re.Pattern | None = None
        if entries:
            self.update(entries)

    def update(self, entries: Mapping[str, str]) -> None:
        for k, v in entries.items():
            key = str(k).strip()
            if key:
                self._entries[key.lower()] = str(v)
        self._rebuild()

    def _rebuild(self) -> None:
        if not self._entries:
            self._pattern = None
            return
        alts = sorted((re.escape(k) for k in self._entries), key=len, reverse=True)
        self._pattern = re.compile(rf"\b({'|'.join(alts)})\b", re.IGNORECASE)

    def apply(self, text: str) -> str:
        if not text or self._pattern is None:
            return text
        return self._pattern.sub(lambda m: self._entries[m.group(1).lower()], text)

    @classmethod
    def from_file(cls, path: str | os.PathLike) -> "PronunciationLexicon":
        p = os.fspath(path)
        with open(p, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            raise ValueError(f"lexicon file {p} must be a JSON object")
        return cls(data)

    def as_dict(self) -> dict[str, str]:
        return dict(self._entries)
