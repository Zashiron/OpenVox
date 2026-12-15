import re

_PUNCT = re.compile(r"[^\w']+", re.UNICODE)


def _norm(token: str) -> str:
    """Compare words case- and punctuation-insensitively ("Hello," == "hello")."""
    return _PUNCT.sub("", token.lower())


class LocalAgreement:
    """LocalAgreement-2 over a *sliding* hypothesis window.

    Each update receives the transcript of the most recent audio window. Once
    an utterance is longer than that window, consecutive hypotheses no longer
    start at the same word, so a plain common-prefix comparison misaligns. To
    handle that, each hypothesis is first aligned against the words already
    committed (the longest committed suffix that re-appears at the start of
    the hypothesis is skipped), and agreement is computed only over the
    *uncommitted* remainder of two consecutive hypotheses.

    Committed words grow monotonically; the volatile tail is whatever of the
    latest hypothesis follows them.
    """

    # how many leading hypothesis words may be junk (a word clipped by the
    # window edge) before the committed-suffix overlap starts
    MAX_LEAD_SKIP = 2

    def __init__(self) -> None:
        self._committed: list[str] = []
        self._prev_new: list[str] = []

    @property
    def committed(self) -> list[str]:
        return list(self._committed)

    def _uncommitted_part(self, tokens: list[str]) -> list[str]:
        """Strip from ``tokens`` the words that repeat the committed tail."""
        if not self._committed or not tokens:
            return list(tokens)
        normed = [_norm(t) for t in tokens]
        ctail = [_norm(t) for t in self._committed]
        for skip in range(0, self.MAX_LEAD_SKIP + 1):
            min_j = 1 if skip == 0 else 2      # demand stronger evidence when skipping
            for j in range(min(len(ctail), len(normed) - skip), min_j - 1, -1):
                if normed[skip:skip + j] == ctail[-j:]:
                    return list(tokens[skip + j:])
        return list(tokens)

    def update(self, tokens: list[str]) -> tuple[list[str], list[str]]:
        new = self._uncommitted_part(tokens)
        agreed: list[str] = []
        for a, b in zip(new, self._prev_new):
            if _norm(a) == _norm(b):
                agreed.append(a)
            else:
                break
        self._committed.extend(agreed)
        volatile = new[len(agreed):]
        self._prev_new = list(volatile)
        return list(self._committed), list(volatile)

    def finalize(self) -> list[str]:
        """Return the best full transcript so far and reset for a new utterance."""
        result = self._committed + self._prev_new
        self._committed = []
        self._prev_new = []
        return result
