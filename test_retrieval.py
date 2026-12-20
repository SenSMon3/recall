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


def test_bom(tmp_path):
    p = tmp_path / "docs"
    p.write_text('\n{"id":"1","text":"ok"}\n', encoding="utf-8-sig")
    assert r.documents(p) == {"1": "ok"}


@pytest.mark.parametrize("last", ['{"id":"a"}', 'null', 'not-json'])
def test_duplicate(tmp_path, last):
    p = tmp_path / "examples"
    p.write_text('{"id":"a"}\n' + last)
    with pytest.raises(ValueError, match=":2:"):
        r.jsonl(p)


def test_postings():
    index = r.build({"a": "one two one", "b": "two"})
    assert index.postings["one"] == {"a": 2}
    assert index.postings["two"] == {"a": 1, "b": 1}
    assert index.mean == 2


def test_ties():
    assert r.ranked({"z": 3, "a": 3, "b": 0, "c": 4}) == ["c", "a", "z"]
    for docs in ({"a": "x", "b": "x"}, {"b": "x", "a": "x"}):
        assert r.bm25(r.build(docs), "x") == ["a", "b"]


def test_bm25_value():
    index = r.build({"a": "one one", "b": "two three"})
    rows = list(r.contributions(index, "one one"))
    assert len(rows) == 1 and rows[0][:2] == ("a", "one")
    assert rows[0][2] == pytest.approx(math.log(2) * 4.4 / 3.2)


def test_length():
    index = r.build({"short": "a", "long": "a b c d"})
    assert r.bm25(index, "a") == ["short", "long"]
    assert r.bm25(index, "a", b=0) == ["long", "short"]
    with pytest.raises(ValueError):
        r.bm25(index, "a", k1=0)


def test_unknown():
    search = r.retriever({"a": "hello", "b": "世界"})
    assert all(not hits for hits in search("unknown").values())
    assert r.unit({}) == r.unit({"a": 0}) == {}


def test_unit():
    assert r.unit({"a": 3, "b": 4, "c": 0}) == pytest.approx({"a": 0.6, "b": 0.8})
    index = r.build({"one": "one"})
    assert r.tfidf(index, {"one": 5, "gone": 1}) == {"one": 1}


def test_dense_reference():
    docs = {"a": "a a a c", "b": "b d", "c": "c a d", "d": "x"}
    index = r.build(docs)
    vectors = r.vector_index(index)
    for query in ["a b", "a a d", "b c", "d x", "nothing"]:
        q = r.tfidf(index, r.Counter(query.split()))
        scores = {}
        for k, text in docs.items():
            doc = r.tfidf(index, r.Counter(text.split()))
            scores[k] = sum(val * doc.get(t, 0) for t, val in q.items())
        assert r.cosine(index, vectors, query) == r.ranked(scores)


def test_rrf_overlap():
    assert r.fuse(["x", "y"], ["z", "y"]) == ["y", "x", "z"]
    assert r.fuse(["a", "b"], ["b", "a"]) == ["a", "b"]


def test_invalid_rankings():
    with pytest.raises(ValueError):
        r.fuse(["x", "x"])
    with pytest.raises(ValueError):
        r.fuse([], offset=-1)
    assert r.fuse() == []


def test_references(tmp_path):
    p = tmp_path / "q"
    for refs in [[], ["bad"], ["a", "a"]]:
        p.write_text(json.dumps({"id": "q", "query": "a", "relevant": refs}))
        with pytest.raises(ValueError):
            bench.questions(p, {"a": "a"})


def test_metrics():
    result = bench.measure(["z", "b", "x"], ["a", "b"], 2)
    assert result["recall"] == result["rr"] == 0.5
    assert result["ndcg"] == pytest.approx(1 / (1 + math.log2(3)))


def test_cutoff():
    assert bench.measure(["b", "a"], ["b", "a"], 1) == {
        "recall": 0.5, "rr": 1, "ndcg": 1}
    assert bench.measure([], ["b"], 3)["ndcg"] == 0
    with pytest.raises(ValueError):
        bench.measure([], ["b"], 0)


def test_macro_average():
    cases = {"1": {"query": "x", "relevant": ["a", "b"]},
             "2": {"query": "y", "relevant": ["c"]}}
    rows = bench.evaluate(lambda _: {"a": ["c"]}, cases, 1)
    assert bench.summary(rows)["a"]["recall"] == 0.5


def test_difference_order():
    def runs(q):
        return {"bm25": [q], "rrf": ["a" if q == "b" else "b"]}

    cases = {c: {"query": c, "relevant": ["a"]} for c in ("b", "a")}
    assert bench.differences(bench.evaluate(runs, cases, 1)) == [(-1, "a"), (1, "b")]


def test_failures():
    docs = r.documents(ROOT / "docs.jsonl")
    cases = bench.questions(ROOT / "queries.jsonl", docs)
    rows = bench.evaluate(r.retriever(docs), cases, 3)
    misses = {row["id"] for row in rows if not row["runs"]["rrf"]["recall"]}
    assert misses == {"q13", "q14"}


def test_report(capsys):
    bench.main(["--json"])
    actual = json.loads(capsys.readouterr().out)
    saved = json.loads((ROOT / "results.json").read_text("utf8"))
    assert actual["k"] == saved["k"] == 3
    for a, b in zip(actual["rows"], saved["rows"], strict=True):
        assert a["id"] == b["id"]
        for method, run in a["runs"].items():
            assert run["top"] == b["runs"][method]["top"]
            assert run["recall"] == pytest.approx(b["runs"][method]["recall"])
