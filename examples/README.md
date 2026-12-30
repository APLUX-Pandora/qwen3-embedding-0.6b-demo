# Examples

## Overview

| Example | What it shows |
| --- | --- |
| [python/short_passage_search.py](python/short_passage_search.py) | Rank multilingual MIRACL short passages (`--lang zh\|en\|ja\|ko\|fr\|es`) |
| [python/long_document_search.py](python/long_document_search.py) | Rank long MLDR documents up to 8192 tokens |
| [python/rag_index.py](python/rag_index.py) | Chunk bilingual docs in `examples/assets/knowledge/`, persist `vectors.npy` + `chunks.json` to `run/rag_index/`, and reload on subsequent queries without re-encoding |

Shared helper: [python/_output.py](python/_output.py) routes native diagnostics to stderr so stdout stays clean.

## Before you run

Complete [Install](../README.md#1-install) and [Get the model](../README.md#2-get-the-model). Run every command from the Demo root in the activated environment. Stop the Web Demo first; examples and the Web Demo share the NPU.

## Python examples

### short_passage_search.py

```bash
python examples/python/short_passage_search.py --lang en
```

```text
Query (en): When did Philip Melanchthon die?
 1. 39209#0  score=0.6048 [labeled positive]
Philip Melanchthon (born Philipp Schwartzerdt; 16 February 1497 – 19 April 1560) was a German Lutheran reformer, collaborator with Martin Luther, the first systematic theologian of the Protestant Reformation, intellectual leader of the Lutheran Reformation, and an influential designer of educational systems. He stands next to Luther and John Calvin as a reformer, theologian, and molder of Protestantism. After Luther himself, he is the primary founder of Lutheranism.
 2. 39209#31  score=0.5695
Both were aware of their mutual position and they thought of it as a divine necessity of their common calling. ...
```

### long_document_search.py

```bash
python examples/python/long_document_search.py
```

```text
Query: How many general-purpose data registers does the CPU have in the 68000 family?
Input limit: 8192 tokens per text
1. doc-en-3800  Motorola 68000  score=0.6003  tokens=8166  3023.4 ms
2. doc-en-9697  ASCII art  score=0.2751  tokens=5585  1795.2 ms
3. doc-en-7486  Computational chemistry  score=0.2352  tokens=4696  1432.3 ms
```

### rag_index.py

First run builds and persists the index from `examples/assets/knowledge/` (`.md` and `.txt` files in English and Chinese):

```bash
python examples/python/rag_index.py
```

```text
Index built: 11 chunks -> run/rag_index (shape=(11, 1024), tokens=443, encode=241.9 ms)

Query: Why does cosine similarity reduce to a dot product for unit vectors?  (encode=20.2 ms)
  1. rag_architecture.txt#1  score=0.6542  Because every stored vector and query vector has unit length, cosine similarity reduces to
  2. local_knowledge_guide.md#2  score=0.4469  为了在二次运行检索时避免重复编码文档，首次建库会把归一化后的 float32 向量落盘到 vectors.npy，把模型标识、向量维度和分块文本保存到 chunks.json；再次
  3. device_maintenance.txt#1  score=0.3660  排查本地服务连通性时，可先访问健康检查接口确认服务已就绪，再通过 curl 或 Python 客户端发送单条测试查询，检查返回向量维度、词元计数与耗时统计是否正常。

Query: 二次运行检索时如何避免重复编码文档？  (encode=21.9 ms)
  1. local_knowledge_guide.md#2  score=0.6303  为了在二次运行检索时避免重复编码文档，首次建库会把归一化后的 float32 向量落盘到 vectors.npy，把模型标识、向量维度和分块文本保存到 chunks.json；再次
  2. rag_architecture.txt#0  score=0.4892  Retrieval-Augmented Generation (RAG) splits reference documents into focused passages, enc
  3. rag_architecture.txt#2  score=0.4251  For long technical documents, splitting by paragraphs first preserves semantic boundaries;
```

Running it a second time verifies `model_id` and `dimensions` and reloads the index from disk with 0 documents re-encoded (pass `--rebuild` to regenerate, or pass a custom query string as a positional argument):

```bash
python examples/python/rag_index.py
```

```text
Index loaded from disk: 11 chunks from run/rag_index (0 documents re-encoded, load=0.55 ms)

Query: Why does cosine similarity reduce to a dot product for unit vectors?  (encode=25.2 ms)
  1. rag_architecture.txt#1  score=0.6542  Because every stored vector and query vector has unit length, cosine similarity reduces to
  2. local_knowledge_guide.md#2  score=0.4469  为了在二次运行检索时避免重复编码文档，首次建库会把归一化后的 float32 向量落盘到 vectors.npy，把模型标识、向量维度和分块文本保存到 chunks.json；再次
  3. device_maintenance.txt#1  score=0.3660  排查本地服务连通性时，可先访问健康检查接口确认服务已就绪，再通过 curl 或 Python 客户端发送单条测试查询，检查返回向量维度、词元计数与耗时统计是否正常。

Query: 二次运行检索时如何避免重复编码文档？  (encode=23.3 ms)
  1. local_knowledge_guide.md#2  score=0.6303  为了在二次运行检索时避免重复编码文档，首次建库会把归一化后的 float32 向量落盘到 vectors.npy，把模型标识、向量维度和分块文本保存到 chunks.json；再次
  2. rag_architecture.txt#0  score=0.4892  Retrieval-Augmented Generation (RAG) splits reference documents into focused passages, enc
  3. rag_architecture.txt#2  score=0.4251  For long technical documents, splitting by paragraphs first preserves semantic boundaries;
```

## Reference

- `data/short_passages.json`: MIRACL dev queries and relevance judgments (Apache-2.0, [LICENSES/Apache-2.0.txt](../LICENSES/Apache-2.0.txt)) with Wikipedia passage text (CC BY-SA 3.0).
- `data/long_documents.json` and `data/*.txt`: MLDR queries and document IDs (MIT, [LICENSES/MIT-MLDR.txt](../LICENSES/MIT-MLDR.txt)) with Wikipedia excerpts (CC BY-SA 4.0).
- `assets/knowledge/`: APLUX-authored bilingual sample documents (Apache-2.0).
