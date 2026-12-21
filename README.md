# recall

A small retrieval benchmark for Chinese notes. It compares BM25 over character bigrams, TF-IDF cosine similarity over single characters, and reciprocal rank fusion of the two lists.

The [12 notes](examples/docs.jsonl) and [14 queries](examples/queries.jsonl) are hand-written. Run it with Python 3.10+ and the standard library.

~~~sh
python bench.py
python bench.py -k 1
python bench.py --json
~~~

| Ranker | Recall@3 | MRR@3 | nDCG@3 |
| --- | ---: | ---: | ---: |
| Bigram BM25 | 0.679 | 0.643 | 0.634 |
| Character TF-IDF | 0.857 | 0.857 | 0.857 |
| Reciprocal rank fusion | 0.857 | 0.821 | 0.831 |

## Two queries worth a look

**q5** asks what's in a folder of images. TF-IDF puts the contact sheet first. Fusion promotes a note about organizing copies instead. The relevant result still makes the top three, so Recall@3 misses the difference. Try `-k 1`.

**q13** asks for similar photos (`雷同照片`). The relevant note uses `图片查重` for duplicate detection. They share no Chinese characters, so both lexical rankers give that note a score of zero.

[Inspect the rankings and scores for each query](examples/results.json)

## Supply your own judgments

~~~sh
python bench.py --docs examples/docs.jsonl --queries examples/queries.jsonl -k 3
~~~

Use one JSON object per line. Documents need `id` and `text`. Queries need `id`, `query` and a list of relevant document IDs in `relevant`. The benchmark scores each query separately and averages across all queries, including misses.

English words and numbers stay together in both tokenizers. To inspect a BM25 score, call `retrieval.contributions(index, query)` for the matching terms and their weights by document.

Run `python -m pytest -q` with pytest installed.
