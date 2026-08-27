"""Compare recall, reciprocal rank and binary nDCG on the same labelled queries."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import fmean

from retrieval import documents, jsonl, retriever


def questions(path, docs):
    rows = jsonl(path)
    if not rows:
        raise ValueError("empty question set")
    for key, item in rows.items():
        text = item.get("query")
        expected = item.get("relevant")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{key}: missing query")
        if (not isinstance(expected, list) or not expected
                or any(not isinstance(v, str) or v not in docs for v in expected)
                or len(set(expected)) != len(expected)):
            raise ValueError(f"{key}: expected unique ids present in the corpus")
    return rows


def measure(ranking, truth, k):
    if type(k) is not int or k < 1 or not truth:
        raise ValueError("expected k >= 1 and a nonempty truth set")
    top = ranking[:k]
    if len(set(top)) != len(top):
        raise ValueError("duplicate document in top k")
    wanted = set(truth)
    ranks = [i for i, key in enumerate(top, 1) if key in wanted]
    dcg = sum(1 / math.log2(i + 1) for i in ranks)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(k, len(wanted)) + 1))
    return {
        "recall": len(ranks) / len(wanted),
        "rr": 1 / ranks[0] if ranks else 0.0,
        "ndcg": dcg / ideal,
    }


def evaluate(search, cases, k):
    rows = []
    for key, item in cases.items():
        row = {"id": key, "query": item["query"], "relevant": item["relevant"], "runs": {}}
        for name, ranking in search(item["query"]).items():
            row["runs"][name] = {
                "top": ranking[:k],
                **measure(ranking, item["relevant"], k),
            }
        rows.append(row)
    return rows


def summary(rows):
    if not rows:
        raise ValueError("nothing to aggregate")
    return {
        name: {
            score: fmean(row["runs"][name][score] for row in rows)
            for score in ("recall", "rr", "ndcg")
        }
        for name in rows[0]["runs"]
    }


def differences(rows, a="bm25", b="rrf"):
    changed = []
    for row in rows:
        delta = row["runs"][b]["recall"] - row["runs"][a]["recall"]
        if delta:
            changed.append((delta, row["id"]))
    return sorted(changed)


def show(rows, k):
    lines = [f"{len(rows)} queries · k={k}", "       recall    MRR   nDCG"]
    for name, scores in summary(rows).items():
        lines.append(f"{name:<6} {scores['recall']:6.3f} {scores['rr']:6.3f} {scores['ndcg']:6.3f}")
    for row in rows:
        run = row["runs"]["rrf"]
        if run["recall"] < 1:
            missed = sorted(set(row["relevant"]) - set(run["top"]))
            lines.append(f"{row['id']} {row['query']} | top {run['top']} | missed {missed}")
    return "\n".join(lines)


def main(argv=None):
    root = Path(__file__).parent / "examples"
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--docs", type=Path, default=root / "docs.jsonl")
    cli.add_argument("--queries", type=Path, default=root / "queries.jsonl")
    cli.add_argument("-k", type=int, default=3)
    cli.add_argument("--json", action="store_true")
    args = cli.parse_args(argv)
    try:
        docs = documents(args.docs)
        rows = evaluate(retriever(docs), questions(args.queries, docs), args.k)
        if args.json:
            payload = {"k": args.k, "scores": summary(rows), "rows": rows}
            print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print(show(rows, args.k))
    except (ValueError, OSError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
