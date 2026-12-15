"""Deterministic text normalization for TTS (numbers, dates, times, units, currency, abbreviations)."""
from __future__ import annotations

import re

_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_ORDINAL_ONES = {
    1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth",
    6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth",
    11: "eleventh", 12: "twelfth", 13: "thirteenth", 14: "fourteenth",
    15: "fifteenth", 16: "sixteenth", 17: "seventeenth", 18: "eighteenth",
    19: "nineteenth",
}
_ORDINAL_TENS = {
    20: "twentieth", 30: "thirtieth", 40: "fortieth", 50: "fiftieth",
    60: "sixtieth", 70: "seventieth", 80: "eightieth", 90: "ninetieth",
}
_MONTHS = (
    "", "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)

_UNITS = {
    "Hz": "hertz", "kHz": "kilohertz", "MHz": "megahertz", "GHz": "gigahertz",
    "ms": "milliseconds", "s": "seconds", "sec": "seconds", "min": "minutes", "hr": "hours",
    "mm": "millimeters", "cm": "centimeters", "m": "meters", "km": "kilometers",
    "mg": "milligrams", "g": "grams", "kg": "kilograms",
    "ml": "milliliters", "L": "liters",
    "dB": "decibels", "V": "volts", "mV": "millivolts", "A": "amps", "mA": "milliamps",
    "W": "watts", "kW": "kilowatts", "Wh": "watt hours", "kWh": "kilowatt hours",
    "mph": "miles per hour", "kph": "kilometers per hour", "fps": "frames per second",
}

_CURRENCIES = {
    "$": ("dollar", "dollars", "cent", "cents"),
    "€": ("euro", "euros", "cent", "cents"),
    "£": ("pound", "pounds", "penny", "pence"),
}

_ABBREV_RULES = (
    (re.compile(r"\be\.g\.", re.I), "for example"),
    (re.compile(r"\bi\.e\.", re.I), "that is"),
    (re.compile(r"\betc\.", re.I), "et cetera"),
    (re.compile(r"\bvs\.", re.I), "versus"),
    (re.compile(r"\bDr\."), "Doctor"),
    (re.compile(r"\bMr\."), "Mister"),
    (re.compile(r"\bMrs\."), "Missus"),
    (re.compile(r"\bMs\."), "Miss"),
    (re.compile(r"\bProf\."), "Professor"),
)


def int_to_words(n: int) -> str:
    if n < 0:
        return "minus " + int_to_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, r = divmod(n, 10)
        return _TENS[t] if r == 0 else f"{_TENS[t]} {_ONES[r]}"
    if n < 1000:
        h, r = divmod(n, 100)
        return f"{_ONES[h]} hundred" if r == 0 else f"{_ONES[h]} hundred {int_to_words(r)}"
    for scale, name in ((1_000_000_000, "billion"), (1_000_000, "million"), (1000, "thousand")):
        if n >= scale:
            q, r = divmod(n, scale)
            left = f"{int_to_words(q)} {name}"
            return left if r == 0 else f"{left} {int_to_words(r)}"
    return str(n)


def ordinal_to_words(n: int) -> str:
    if n <= 0:
        return int_to_words(n)
    if n in _ORDINAL_ONES:
        return _ORDINAL_ONES[n]
    if n in _ORDINAL_TENS:
        return _ORDINAL_TENS[n]
    if n < 100:
        t, r = divmod(n, 10)
        return f"{_TENS[t]} {_ORDINAL_ONES[r]}"
    words = int_to_words(n).split()
    last = words[-1]
    if last in _ONES[1:20]:
        idx = _ONES.index(last)
        words[-1] = _ORDINAL_ONES[idx]
    elif last in _TENS:
        idx = _TENS.index(last) * 10
        words[-1] = _ORDINAL_TENS[idx]
    else:
        words[-1] = last + "th"
    return " ".join(words)


def _year_words(year: int) -> str:
    if 2000 <= year <= 2009:
        return int_to_words(year)
    if 1900 <= year <= 2099:
        hi, lo = divmod(year, 100)
        if lo == 0:
            return f"{int_to_words(hi)} hundred"
        if lo < 10:
            return f"{int_to_words(hi)} oh {int_to_words(lo)}"
        return f"{int_to_words(hi)} {int_to_words(lo)}"
    return int_to_words(year)


def _decimal_words(num_str: str) -> str:
    clean = num_str.replace(",", "")
    if "." not in clean:
        return int_to_words(int(clean))
    whole, frac = clean.split(".", 1)
    whole_w = int_to_words(int(whole)) if whole else "zero"
    frac_w = " ".join(_ONES[int(d)] for d in frac)
    return f"{whole_w} point {frac_w}"


def normalize_text(text: str, language: str | None = "en") -> str:
    """Expand numbers, dates, times, units, currencies, and abbreviations."""
    if not text or not text.strip():
        return text
    lang = (language or "en").lower()
    if not lang.startswith("en"):
        return text

    out = text

    # ISO dates: YYYY-MM-DD
    def _iso_date(m: re.Match) -> str:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{_MONTHS[mo]} {ordinal_to_words(d)}, {_year_words(y)}"
        return m.group(0)

    out = re.sub(r"\b(\d{4})-(\d{2})-(\d{2})\b", _iso_date, out)

    # US dates: MM/DD/YYYY
    def _slash_date(m: re.Match) -> str:
        mo, d, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{_MONTHS[mo]} {ordinal_to_words(d)}, {_year_words(y)}"
        return m.group(0)

    out = re.sub(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", _slash_date, out)

    # Times: HH:MM (optional AM/PM)
    def _time_sub(m: re.Match) -> str:
        h, mi = int(m.group(1)), int(m.group(2))
        suffix = (m.group(3) or "").strip()
        if h > 23 or mi > 59:
            return m.group(0)
        h_w = int_to_words(h)
        if mi == 0:
            base = f"{h_w} o'clock" if not suffix else h_w
        elif mi < 10:
            base = f"{h_w} oh {int_to_words(mi)}"
        else:
            base = f"{h_w} {int_to_words(mi)}"
        if suffix:
            letters = " ".join(c.upper() for c in suffix if c.isalpha())
            return f"{base} {letters}"
        return base

    out = re.sub(r"\b(\d{1,2}):(\d{2})(?:\s*(am|pm|a\.m\.|p\.m\.))?\b", _time_sub, out, flags=re.I)

    # Currencies: $42.50, €10, £5.25
    def _currency_sub(m: re.Match) -> str:
        sym = m.group(1)
        whole = int(m.group(2).replace(",", ""))
        cents_str = m.group(3)
        sg, pl, c_sg, c_pl = _CURRENCIES[sym]
        w_unit = sg if whole == 1 else pl
        res = f"{int_to_words(whole)} {w_unit}"
        if cents_str is not None:
            cents = int(cents_str[:2].ljust(2, "0"))
            if cents > 0:
                c_unit = c_sg if cents == 1 else c_pl
                res += f" and {int_to_words(cents)} {c_unit}"
        return res

    out = re.sub(r"([$€£])(\d[\d,]*)(?:\.(\d{1,2}))?\b", _currency_sub, out)

    # Percentages: 50% or 3.5%
    out = re.sub(
        r"\b(\d[\d,]*(?:\.\d+)?)\s*%",
        lambda m: f"{_decimal_words(m.group(1))} percent",
        out,
    )

    # Temperatures: 25°C / 72°F
    out = re.sub(
        r"\b(-?\d+(?:\.\d+)?)\s*°\s*([CF])\b",
        lambda m: f"{_decimal_words(m.group(1))} degrees {'Celsius' if m.group(2) == 'C' else 'Fahrenheit'}",
        out,
    )

    # Units: 16 kHz, 5 km, etc.
    unit_pat = "|".join(sorted((re.escape(u) for u in _UNITS), key=len, reverse=True))
    out = re.sub(
        rf"\b(\d[\d,]*(?:\.\d+)?)\s*({unit_pat})\b",
        lambda m: f"{_decimal_words(m.group(1))} {_UNITS[m.group(2)]}",
        out,
    )

    # Abbreviations
    for pat, repl in _ABBREV_RULES:
        out = pat.sub(repl, out)

    # Ordinals: 1st, 2nd, 3rd, 21st
    out = re.sub(
        r"\b(\d+)(?:st|nd|rd|th)\b",
        lambda m: ordinal_to_words(int(m.group(1))),
        out,
    )

    # Remaining numbers (integers and decimals up to 12 digits)
    out = re.sub(
        r"(?<![A-Za-z0-9_])(-?\d{1,3}(?:,\d{3})+|-?\d+)(?:\.(\d+))?(?![A-Za-z0-9_])",
        lambda m: (
            ("minus " if m.group(1).startswith("-") else "")
            + _decimal_words(m.group(1).lstrip("-") + (f".{m.group(2)}" if m.group(2) else ""))
        ),
        out,
    )

    return " ".join(out.split())
