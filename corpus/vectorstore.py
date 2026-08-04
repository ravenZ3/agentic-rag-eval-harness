from pathlib import Path
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from config import CHROMA_PERSIST_DIR, CHROMA_COLLECTION, INGEST_BATCH_SIZE, EMBED_MODEL

PERSIST_DIR = Path(CHROMA_PERSIST_DIR)
COLLECTION_NAME = CHROMA_COLLECTION

# Model already cached at ~/.cache/huggingface/hub/ - no download on repeat runs.
_EMBEDDINGS = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

_bm25_index = None
_bm25_docs = None


def get_vectorstore() -> Chroma:
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=_EMBEDDINGS,
        persist_directory=str(PERSIST_DIR),
    )


def _scalarize(value):
    # Chroma metadata accepts only str/int/float/bool; flatten lists/tuples
    # (e.g. authors) into a comma-joined string so the data is preserved.
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v) for v in value)
    return value


def ingest_papers(papers: list[dict]) -> None:
    vs = get_vectorstore()
    docs = [
        Document(
            page_content=p["text"],
            metadata={k: _scalarize(v) for k, v in p.items() if k != "text"},
        )
        for p in papers
    ]
    for i in range(0, len(docs), INGEST_BATCH_SIZE):
        vs.add_documents(docs[i : i + INGEST_BATCH_SIZE])
        print(f"  ingested {min(i + INGEST_BATCH_SIZE, len(docs))}/{len(docs)}")


def similarity_search(query: str, k: int = 4) -> list[str]:
    vs = get_vectorstore()
    docs = vs.similarity_search(query, k=k)
    return [d.page_content for d in docs]


def _get_bm25() -> tuple[BM25Okapi, list[str]]:
    # Lazily built and cached in-process: BM25 needs the full corpus tokenized,
    # which Chroma's ANN index doesn't expose incrementally.
    global _bm25_index, _bm25_docs
    if _bm25_index is None:
        docs = get_vectorstore().get()["documents"]
        _bm25_docs = docs
        _bm25_index = BM25Okapi([doc.lower().split() for doc in docs])
    return _bm25_index, _bm25_docs


def keyword_search(query: str, k: int = 4) -> list[str]:
    """Lexical (BM25) search over the same corpus as similarity_search."""
    index, docs = _get_bm25()
    if not docs:
        return []
    scores = index.get_scores(query.lower().split())
    top_idx = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)[:k]
    return [docs[i] for i in top_idx]


def _reciprocal_rank_fusion(*ranked_lists: list[str], k: int, rrf_k: int = 60) -> list[str]:
    """Combine multiple ranked lists by reciprocal rank, not raw score, since
    BM25 and cosine-similarity scores live on different scales and aren't
    directly comparable. Fused by page_content identity."""
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (rrf_k + rank + 1)
    fused = sorted(scores, key=lambda doc: scores[doc], reverse=True)
    return fused[:k]


def hybrid_search(query: str, k: int = 4, candidate_pool: int = 10) -> list[str]:
    """Dense (vector) + sparse (BM25) retrieval fused via Reciprocal Rank Fusion."""
    dense = similarity_search(query, k=candidate_pool)
    sparse = keyword_search(query, k=candidate_pool)
    return _reciprocal_rank_fusion(dense, sparse, k=k)
