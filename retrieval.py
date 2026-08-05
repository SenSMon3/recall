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


def jsonl(path):
    rows = {}
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: invalid JSON") from exc
            key = item.get("id") if isinstance(item, dict) else None
            if not isinstance(key, str) or not key.strip() or key in rows:
                raise ValueError(f"{path}:{number}: missing or repeated id")
            rows[key] = item
    return rows


def documents(path):
    result = {}
    for key, item in jsonl(path).items():
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{key}: expected text")
        result[key] = text
    if not result:
        raise ValueError("empty corpus")
    return result


@dataclass
class Index:
    postings: dict
    lengths: dict
    mean: float
    tokenize: Callable[[str], Iterable[str]]


def build(docs, tokenize=tokens):
    postings = defaultdict(dict)
    lengths = {}
    for key, text in docs.items():
        terms = Counter(tokenize(text))
        lengths[key] = sum(terms.values())
        for term, count in terms.items():
            postings[term][key] = count
    mean = sum(lengths.values()) / len(lengths) if lengths else 0
    return Index(dict(postings), lengths, mean, tokenize)


def ranked(scores):
    return sorted(
        (key for key, value in scores.items() if value > 0),
        key=lambda key: (-scores[key], key),
    )


def contributions(index, query, k1=1.2, b=0.75):
    if not 0 <= b <= 1 or not math.isfinite(k1) or k1 <= 0:
        raise ValueError("need k1 > 0 and 0 <= b <= 1")
    n = len(index.lengths)
    for term in sorted(set(index.tokenize(query))):
        posting = index.postings.get(term, {})
        df = len(posting)
        idf = math.log1p((n - df + 0.5) / (df + 0.5))
        for key, tf in posting.items():
            length = index.lengths[key] / index.mean
            denominator = tf + k1 * (1 - b + b * length)
            yield key, term, idf * (k1 + 1) * tf / denominator


def bm25(index, query, **kwargs):
    totals = Counter()
    for key, _, value in contributions(index, query, **kwargs):
        totals[key] += value
    return ranked(totals)


def unit(weights):
    norm = math.hypot(*weights.values())
    return {term: value / norm for term, value in weights.items() if value} if norm else {}


def tfidf(index, counts):
    weights = {}
    for term, count in counts.items():
        df = len(index.postings.get(term, {}))
        if df and count > 0:
            idf = math.log((len(index.lengths) + 1) / (df + 1)) + 1
            weights[term] = (1 + math.log(count)) * idf
    return unit(weights)


def vector_index(index):
    counts = defaultdict(dict)
    for term, posting in index.postings.items():
        for key, tf in posting.items():
            counts[key][term] = tf
    result = defaultdict(dict)
    for key, terms in counts.items():
        for term, weight in tfidf(index, terms).items():
            result[term][key] = weight
    return dict(result)


def cosine(index, vectors, query):
    query_vector = tfidf(index, Counter(index.tokenize(query)))
    scores = Counter()
    for term, weight in query_vector.items():
        for key, value in vectors[term].items():
            scores[key] += weight * value
    return ranked(scores)


def fuse(*lists, offset=60):
    if type(offset) is not int or offset < 0:
        raise ValueError("offset must be a nonnegative integer")
    scores = Counter()
    for items in lists:
        seen = set()
        for rank, key in enumerate(items, start=1):
            if key in seen:
                raise ValueError("a ranked list contains a duplicate")
            seen.add(key)
            scores[key] += 1 / (offset + rank)
    return ranked(scores)


def retriever(docs):
    pairs = build(docs)
    singles = build(docs, chars)
    vectors = vector_index(singles)

    def search(query):
        words = bm25(pairs, query)
        vector = cosine(singles, vectors, query)
        return {"bm25": words, "tfidf": vector, "rrf": fuse(words, vector)}

    return search
