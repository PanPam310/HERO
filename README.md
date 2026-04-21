# HERO

**H**ierarchical **E**ntity-**R**elational **O**rganizer — A graph-based memory system for AI agents.

HERO structures unstructured text into a layered knowledge graph and retrieves context through hybrid graph traversal and dense retrieval, enabling agents to reason over long-term memories with entity-aware precision.

---

## Overview

HERO is built around a **four-layer graph abstraction**:

| Layer | Description |
|-------|-------------|
| **Trace** | Document chunks — coarse-grained memory units |
| **Unit** | Sentence-level segments within traces — fine-grained memory units |
| **Entity** | Named entities extracted via LLM-based NER |
| **Fact** | Structured facts extracted from traces via LLM reasoning |

At retrieval time, the system seeds from query entities, expands through alias matching, and propagates relevance via **Personalized PageRank (PPR)** over the heterogeneous entity-trace-fact graph. The result is a ranked set of traces that balances semantic similarity, structural proximity, and temporal coherence.



---

## License

MIT License — see [LICENSE](LICENSE) for details.
