import re
from collections.abc import Iterable, Iterator

_CLAUSE = re.compile(r'.+?(?:[,;:](?=\s|$)|$)', re.DOTALL)
_TERM_END = re.compile(r'[.!?]+(?=\s|$)')   # complete text: end of string counts
_TERM = re.compile(r'[.!?]+(?=\s)')         # streaming: need the following space
_LAST_TOKEN = re.compile(r'(\S+)$')

# A "." after these does not end a sentence ("Dr. Smith", "e.g. this").
_ABBREVIATIONS = frozenset({
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "mt", "vs", "e.g", "i.e",
    "a.m", "p.m", "u.s", "u.k",
    "lt", "col", "gen", "capt", "sgt", "rev", "fig", "approx", "dept", "est",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
})


def _is_abbreviation_dot(text: str, dot: int) -> bool:
    """True if the '.' at index ``dot`` closes an abbreviation or an initial."""
    m = _LAST_TOKEN.search(text, 0, dot)
    if not m:
        return False
    token = m.group(1).lstrip("\"'([{")
    if token.lower() in _ABBREVIATIONS:
        return True
    return len(token) == 1 and token.isupper()      # an initial: "J. R. R. Tolkien"


def _sentence_ends(text: str, pattern: re.Pattern):
    for m in pattern.finditer(text):
        if m.group() == "." and _is_abbreviation_dot(text, m.start()):
            continue
        yield m.end()


def _sentences(text: str) -> list[str]:
    out, start = [], 0
    for end in _sentence_ends(text, _TERM_END):
        out.append(text[start:end])
        start = end
    out.append(text[start:])
    return out


def _norm(s: str) -> str:
    return " ".join(s.split())


def _pack_words(text: str, max_chars: int) -> list[str]:
    out, cur = [], ""
    for word in text.split():
        if cur and len(cur) + 1 + len(word) > max_chars:
            out.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}" if cur else word
    if cur:
        out.append(cur)
    return out


def split_text(text: str, max_chars: int = 160) -> list[str]:
    segments: list[str] = []
    for raw in _sentences(text or ""):
        sentence = _norm(raw)
        if not sentence:
            continue
        if len(sentence) <= max_chars:
            segments.append(sentence)
            continue
        # too long: split on clauses, then hard-pack words if a clause is still long
        for clause_match in _CLAUSE.finditer(sentence):
            clause = _norm(clause_match.group())
            if not clause:
                continue
            if len(clause) <= max_chars:
                segments.append(clause)
            else:
                segments.extend(_pack_words(clause, max_chars))
    return segments


def iter_sentences(chunks: Iterable[str], max_chars: int = 160) -> Iterator[str]:
    """Aggregate a stream of text chunks into complete sentences, lazily.

    Yields a sentence as soon as a terminator (. ? !) followed by whitespace is
    seen; splits an over-length terminator-free run at the last space before
    max_chars; yields the trailing remainder when the input ends."""
    buf = ""
    for chunk in chunks:
        buf += chunk
        while True:
            i = next(_sentence_ends(buf, _TERM), None)
            if i is not None:
                sent = buf[:i].strip()
                buf = buf[i:].lstrip()
                if sent:
                    yield sent
                continue
            if len(buf) >= max_chars:
                cut = buf.rfind(' ', 0, max_chars)
                if cut <= 0:
                    cut = max_chars
                sent = buf[:cut].strip()
                buf = buf[cut:].lstrip()
                if sent:
                    yield sent
                continue
            break
    tail = buf.strip()
    if tail:
        yield tail
