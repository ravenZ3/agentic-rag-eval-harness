from langchain_core.tools import tool
from config import RETRIEVAL_K


@tool
def vector_search(query: str, k: int = RETRIEVAL_K) -> list[str]:
    """Semantic search over the arXiv corpus. Best for conceptual questions
    where the answer may be phrased differently than the query."""
    from corpus.vectorstore import similarity_search
    return similarity_search(query, k=k)


@tool
def keyword_search(query: str, k: int = RETRIEVAL_K) -> list[str]:
    """Lexical (BM25) search over the arXiv corpus. Best when the sub-goal
    names a specific model, method, acronym, or exact term that should be
    matched literally rather than semantically."""
    from corpus.vectorstore import keyword_search as _keyword_search
    return _keyword_search(query, k=k)


@tool
def hybrid_search(query: str, k: int = RETRIEVAL_K) -> list[str]:
    """Combined dense + lexical search (Reciprocal Rank Fusion over
    vector_search and keyword_search). Best when the sub-goal is ambiguous
    or unsure whether the answer needs semantic or exact-term matching."""
    from corpus.vectorstore import hybrid_search as _hybrid_search
    return _hybrid_search(query, k=k)


RETRIEVAL_TOOLS = {
    "vector_search": vector_search,
    "keyword_search": keyword_search,
    "hybrid_search": hybrid_search,
}
