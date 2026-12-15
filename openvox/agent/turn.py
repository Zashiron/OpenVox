from dataclasses import dataclass


@dataclass
class Turn:
    role: str      # "user" or "assistant"
    text: str
    interrupted: bool = False


class ConversationHistory:
    def __init__(self, max_turns: int = 12, max_chars: int | None = None) -> None:
        self._max = max(1, max_turns)
        self._max_chars = max_chars
        self._turns: list[Turn] = []

    def append(self, turn: Turn) -> None:
        self._turns.append(turn)
        if len(self._turns) > self._max:
            self._turns = self._turns[-self._max:]
        if self._max_chars is not None:
            while len(self._turns) > 1 and sum(len(t.text) for t in self._turns) > self._max_chars:
                self._turns.pop(0)

    def __iter__(self):
        return iter(self._turns)

    def __len__(self):
        return len(self._turns)

    def __getitem__(self, i):
        return self._turns[i]
