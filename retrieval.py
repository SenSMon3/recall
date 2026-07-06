"""Small in-memory retrieval baselines. All ranking ties break on document ID."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import unicodedata


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def tokens_by_script(text):
    return re.findall(r"[\u3400-\u9fff]+|[a-z0-9]+", normalize(text))


def tokens(text):
    for word in tokens_by_script(text):
        if word[0].isascii() or len(word) == 1:
            yield word
        else:
            for i in range(len(word) - 1):
                yield word[i : i + 2]


def chars(text):
    for word in tokens_by_script(text):
        if word[0].isascii():
            yield word
        else:
            yield from word
