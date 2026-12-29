"""Which of the OCR languages a document is written in."""
from __future__ import annotations

import re
from collections import Counter
from typing import Iterable

# frequent words that the other lists don't have
COMMON = {
    "eng": frozenset("the of and to is that for it with as was on are be this by at from or have an not they which "
                     "you were his her their will would there been has had but we can all".split()),
    "ita": frozenset("il lo gli la le di del dello della dei degli delle che è e un una uno per con non sono da dal "
                     "dalla nel nella al alla ai alle si questo questa anche come più ma o ha hanno essere".split()),
}
MIN_FOUND = 3
CLEAR = 3  # times as many as any other language


def main_language(codes: str, texts: Iterable[str]) -> str:
    """One of the Tesseract codes in "ita+eng", or "" when the text doesn't tell.

    Tesseract's own labels are no help: it mostly gives every word the first language."""
    asked = list(dict.fromkeys(c for c in codes.split("+") if c))
    if len(asked) == 1:
        return asked[0]
    if not asked or any(c not in COMMON for c in asked):
        return ""
    words = Counter(w for text in texts for w in re.findall(r"[^\W\d_]+", text.lower()))
    found = sorted(((sum(words[w] for w in COMMON[c]), c) for c in asked), reverse=True)
    (best, code), (second, _) = found[:2]
    return code if best >= MIN_FOUND and best >= CLEAR * second else ""
