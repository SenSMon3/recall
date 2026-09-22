import json
import math
from pathlib import Path

import pytest

import bench
import retrieval as r

ROOT = Path(__file__).parent / "examples"


def test_normalize():
    assert r.normalize("　ＣＳＶ \t  转换\n") == "csv 转换"


def test_tokens():
    assert list(r.tokens("图，画板 SSE解析器")) == ["图", "画板", "sse", "解析", "析器"]
    assert list(r.tokens("///")) == []


def test_characters():
    assert list(r.chars("7天前 VTT")) == ["7", "天", "前", "vtt"]
