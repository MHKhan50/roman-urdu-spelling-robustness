"""Common Roman Urdu spelling variants.

Roman Urdu has no standard spelling: the same word is typed several ways
("bohat", "bohot", "bahut", "bht"). Each group lists one word's common
spellings; the first entry is the canonical form used by the normaliser.
The list covers frequent function words and evaluative words seen in social
media and review text. It is hand-written and deliberately small; it is not a
complete model of Roman Urdu orthography.
"""
from __future__ import annotations

import re
from typing import Dict, List

GROUPS: List[List[str]] = [
    ["hai", "hy", "he", "hay", "hae"],
    ["hain", "hn", "hen", "hein"],
    ["nahi", "nai", "nahin", "nhi", "ni"],
    ["bohat", "bohot", "bahut", "bht", "bhut"],
    ["acha", "achha", "accha", "acchha", "achaa"],
    ["kya", "kia", "kiya"],
    ["mein", "main", "me", "mai"],
    ["ke", "k", "kay"],
    ["aur", "or", "aor"],
    ["yeh", "ye", "yh"],
    ["woh", "wo", "vo"],
    ["kar", "kr"],
    ["karna", "krna"],
    ["raha", "rha"],
    ["rahi", "rhi"],
    ["bhi", "bi"],
    ["sab", "sb"],
    ["kuch", "kch", "kuchh"],
    ["theek", "thik", "thek", "thk"],
    ["kyun", "q", "kyon", "kiun"],
    ["aap", "ap"],
    ["tum", "tm"],
    ["mujhe", "mjhe", "mujhay"],
    ["zyada", "ziada", "ziyada", "zyda"],
    ["saath", "sath"],
    ["liye", "lie", "liay"],
    ["gaya", "gya"],
    ["gayi", "gai", "gyi"],
    ["pasand", "psnd"],
    ["zabardast", "zbrdst", "zaberdast"],
    ["bilkul", "bilkl"],
    ["abhi", "abi"],
    ["sirf", "srf"],
    ["bekar", "bakar", "bekaar"],
    ["bakwas", "bkwas", "bakwaas"],
]

CANONICAL: Dict[str, str] = {}
ALTERNATIVE: Dict[str, str] = {}
for group in GROUPS:
    for i, word in enumerate(group):
        if word in CANONICAL:
            raise ValueError(f"spelling {word!r} appears in two groups")
        CANONICAL[word] = group[0]
        # A different spelling of the same word: the next one in the group, wrapping round.
        ALTERNATIVE[word] = group[(i + 1) % len(group)]

_WORD = re.compile(r"[A-Za-z']+")


def swap_variants(text: str) -> str:
    """Replace every known word with another common spelling of the same word."""
    def repl(m: re.Match) -> str:
        w = m.group(0)
        alt = ALTERNATIVE.get(w.lower())
        return alt if alt else w
    return _WORD.sub(repl, text)


def normalise(text: str) -> str:
    """Lower-case, cut letters repeated three or more times to two, and map known spellings (also with a doubled letter undone) to one form."""
    t = re.sub(r"([a-z])\1{2,}", r"\1\1", text.lower())

    def canon(m: re.Match) -> str:
        w = m.group(0)
        if w in CANONICAL:
            return CANONICAL[w]
        single = re.sub(r"([a-z])\1", r"\1", w)  # "bohott" -> "bohot"
        return CANONICAL.get(single, w)

    t = _WORD.sub(canon, t)
    return " ".join(t.split())


def coverage(texts) -> float:
    """Share of word tokens that belong to a known variant group."""
    total = hit = 0
    for text in texts:
        for w in _WORD.findall(text.lower()):
            total += 1
            hit += w in CANONICAL
    return hit / total if total else 0.0
