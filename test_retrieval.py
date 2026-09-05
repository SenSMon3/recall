import json
import math
from pathlib import Path

import pytest

import bench
import retrieval as r

ROOT = Path(__file__).parent / "examples"


def test_normalize():
    assert r.normalize("　ＣＳＶ \t  转换\n") == "csv 转换"
