"""UI strings from locale.yml, in the system language when available."""
from __future__ import annotations

import functools
import locale
import os
from pathlib import Path

import yaml


@functools.lru_cache(maxsize=1)
def _strings() -> dict[str, dict[str, str]]:
    return yaml.safe_load((Path(__file__).with_name("locale.yml")).read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=1)
def language() -> str:
    lang = os.environ.get("PDFEDIT_LANG") or (locale.getlocale()[0] or os.environ.get("LANG", "en"))
    return lang[:2].lower()


def tr(key: str, **fmt) -> str:
    entry = _strings()[key]
    text = entry.get(language()) or entry["en"]
    return text.format(**fmt) if fmt else text
