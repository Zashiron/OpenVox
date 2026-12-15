"""Lightweight SSML subset parser for TTS (<speak>, <break>, <prosody rate>, <say-as>)."""
from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

log = logging.getLogger(__name__)

SUPPORTED_TAGS = frozenset({"speak", "break", "prosody", "say-as"})


@dataclass(frozen=True)
class SSMLSegment:
    text: str = ""
    speed_scale: float = 1.0
    pause_s: float = 0.0


def _parse_time_s(val: str | None) -> float:
    if not val:
        return 0.25
    s = val.strip().lower()
    try:
        if s.endswith("ms"):
            return max(0.0, min(10.0, float(s[:-2]) / 1000.0))
        if s.endswith("s"):
            return max(0.0, min(10.0, float(s[:-1])))
        return max(0.0, min(10.0, float(s)))
    except ValueError:
        return 0.25


def _parse_rate(val: str | None) -> float:
    if not val:
        return 1.0
    s = val.strip().lower()
    presets = {"x-slow": 0.6, "slow": 0.8, "medium": 1.0, "fast": 1.25, "x-fast": 1.5}
    if s in presets:
        return presets[s]
    try:
        if s.endswith("%"):
            return max(0.25, min(4.0, float(s[:-1]) / 100.0))
        return max(0.25, min(4.0, float(s)))
    except ValueError:
        return 1.0


def _say_as(text: str, interpret_as: str | None) -> str:
    mode = (interpret_as or "").strip().lower()
    if mode in ("characters", "spell-out"):
        return " ".join(c for c in text.strip() if not c.isspace())
    if mode == "digits":
        names = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
                 "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine"}
        return " ".join(names.get(c, c) for c in text.strip() if not c.isspace())
    return text


def is_ssml(text: str) -> bool:
    s = text.lstrip()
    return s.startswith("<speak") or bool(re.search(r"<(break|prosody|say-as)\b", text))


def parse_ssml(text: str) -> list[SSMLSegment]:
    """Parse supported SSML tags into playable segments; warn & strip unsupported tags."""
    if not is_ssml(text):
        return [SSMLSegment(text=text)]

    wrapped = text.strip()
    if not wrapped.startswith("<speak"):
        wrapped = f"<speak>{wrapped}</speak>"
    try:
        root = ET.fromstring(wrapped)
    except ET.ParseError as exc:
        log.warning("Malformed SSML (%s); falling back to tag-stripped plain text.", exc)
        plain = re.sub(r"<[^>]+>", " ", text)
        return [SSMLSegment(text=" ".join(plain.split()))]

    segments: list[SSMLSegment] = []

    def walk(elem: ET.Element, rate: float) -> None:
        tag = elem.tag.split("}")[-1].lower()
        cur_rate = rate
        if tag not in SUPPORTED_TAGS:
            log.warning("Unsupported SSML tag <%s>; stripping tag and keeping inner text.", tag)
        if tag == "break":
            pause = _parse_time_s(elem.attrib.get("time"))
            if pause > 0:
                segments.append(SSMLSegment(pause_s=pause))
            if elem.tail and elem.tail.strip():
                segments.append(SSMLSegment(text=elem.tail.strip(), speed_scale=rate))
            return
        if tag == "prosody":
            cur_rate = max(0.25, min(4.0, rate * _parse_rate(elem.attrib.get("rate"))))
        if tag == "say-as":
            spoken = _say_as("".join(elem.itertext()), elem.attrib.get("interpret-as"))
            if spoken.strip():
                segments.append(SSMLSegment(text=spoken.strip(), speed_scale=cur_rate))
            if elem.tail and elem.tail.strip():
                segments.append(SSMLSegment(text=elem.tail.strip(), speed_scale=rate))
            return

        if elem.text and elem.text.strip():
            segments.append(SSMLSegment(text=elem.text.strip(), speed_scale=cur_rate))
        for child in elem:
            walk(child, cur_rate)
        if elem.tail and elem.tail.strip():
            segments.append(SSMLSegment(text=elem.tail.strip(), speed_scale=rate))

    walk(root, 1.0)
    return segments or [SSMLSegment(text="")]
