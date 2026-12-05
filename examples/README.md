# Examples

## Overview

| Example | What it shows |
| --- | --- |
| [python/short_passage_search.py](python/short_passage_search.py) | Rank ten labeled MIRACL passages for a query in one of six languages. |
| [python/long_document_search.py](python/long_document_search.py) | Rank three MLDR document excerpts and show the encoded input length and time. |
| [python/rag_index.py](python/rag_index.py) | Build a persistent local RAG vector index (`vectors.npy` + `chunks.json`) and reload it on subsequent queries without re-encoding documents. |

## Before you run

Complete [Install](../README.md#1-install) and [Get the model](../README.md#2-get-the-model). Run every command from the Demo root in the activated environment. Stop the Web Demo first; examples and the Web Demo share the NPU.

## Python examples

All three examples use the SDK to encode a query with the Qwen instruction prefix and documents as plain text. They rank the results by cosine similarity, calculated as a dot product of unit vectors.

### short_passage_search.py

Each language has one query and ten judged passages. The output shows the passage ID, score, original text and a marker for each labeled positive.

```bash
python examples/python/short_passage_search.py
python examples/python/short_passage_search.py --lang zh
```

| Option | Default | Purpose |
| --- | --- | --- |
| `--lang` | `en` | Choose `zh`, `en`, `ja`, `ko`, `fr` or `es`. |
| `--model-dir` | `models` | Local model folder. |

Output (first result, excerpted):

```text
Query (en): When did Philip Melanchthon die?
 1. 39209#0  score=0.6918 [labeled positive]
Philip Melanchthon (born Philipp Schwartzerdt; 16 February 1497 – 19 April 1560) was a German Lutheran reformer, collaborator with Martin Luther, the first…
```

### long_document_search.py

The example ranks three document excerpts. Input counts and encode times are reported by the SDK via `encode_with_metadata()` and include any special tokens. The SDK accepts up to 8192 input tokens per text.

```bash
python examples/python/long_document_search.py
```

| Option | Default | Purpose |
| --- | --- | --- |
| `--model-dir` | `models` | Local model folder. |

Output (excerpt):

```text
Query: How many general-purpose data registers does the CPU have in the 68000 family?
Input limit: 8192 tokens per text
1. doc-en-3800  Motorola 68000  score=0.5989  tokens=8166  encode=3041.8 ms
2. doc-en-9697  ASCII art  score=0.2577  tokens=5585  encode=1788.2 ms
3. doc-en-7486  Computational chemistry  score=0.2287  tokens=4696  encode=1373.2 ms
```

### rag_index.py

Demonstrates offline RAG index persistence using only `numpy` and JSON (no extra vector database dependencies). The first run encodes the sample passages and writes `vectors.npy` and `chunks.json` under `run/rag_index/`. Subsequent runs load the index from disk in under 1 ms and encode only the query.

```bash
python examples/python/rag_index.py            # build index on first run and query
python examples/python/rag_index.py            # reload saved index (0 docs re-encoded)
python examples/python/rag_index.py --rebuild  # force rebuild
```

| Option | Default | Purpose |
| --- | --- | --- |
| `--model-dir` | `models` | Local model folder. |
| `--index-dir` | `run/rag_index` | Folder for `vectors.npy` and `chunks.json`. |
| `--query` | Sample question | Custom query text. |
| `--rebuild` | Off | Re-encode documents even when an index exists. |
| `--top-k` | `5` | Number of ranked chunks to print. |

Output (first run builds the index; second run reloads from disk):

```text
Index built: 10 chunks -> run/rag_index (shape=(10, 1024), encode=381.1 ms)
Query: When did Philip Melanchthon die? (encode=21.3 ms)
 1. 39209#0  score=0.6918  Philip Melanchthon (born Philipp Schwartzerdt; 16 February 1497 – 19 April 1560) was a German Lutheran reformer, collaborator with Martin Lu...
 2. 39209#31  score=0.6253  Both were aware of their mutual position and they thought of it as a divine necessity of their common calling. Melanchthon wrote in 1520, "I...
```

```text
Index loaded from disk: 10 chunks from run/rag_index (0 docs re-encoded, load=0.4 ms)
Query: When did Philip Melanchthon die? (encode=22.6 ms)
 1. 39209#0  score=0.6918  Philip Melanchthon (born Philipp Schwartzerdt; 16 February 1497 – 19 April 1560) was a German Lutheran reformer, collaborator with Martin Lu...
```

## Reference

- The queries and relevance judgments in [the short-passage samples](data/short_passages.json) come from the [MIRACL project](https://arxiv.org/abs/2210.09984), [topics and qrels](https://huggingface.co/datasets/miracl/miracl), under [Apache 2.0](../LICENSES/Apache-2.0.txt). Passage text comes from the [MIRACL corpus](https://huggingface.co/datasets/miracl/miracl-corpus). The text is by the linked Wikipedia article contributors and is shared under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Each record links to the article and its contribution history. MIRACL extracted the plain-text passages from the original articles.
- The query and document IDs in [the long-document samples](data/long_documents.json) come from [MLDR](https://huggingface.co/datasets/Shitao/MLDR) by Jianlv Chen, Shitao Xiao, Peitian Zhang, Kun Luo, Defu Lian and Zheng Liu. The dataset specifies the [MIT License](https://opensource.org/license/mit). The document excerpts are adapted from the English Wikipedia articles by their respective contributors under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). MLDR extracted the plain text. This example selects consecutive sections and trims trailing whitespace.
  - [ASCII art](https://en.wikipedia.org/wiki/ASCII_art)
  - [Motorola 68000](https://en.wikipedia.org/wiki/Motorola_68000)
  - [Computational chemistry](https://en.wikipedia.org/wiki/Computational_chemistry)
