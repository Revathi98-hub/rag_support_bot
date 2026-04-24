"""
retrieval.py - Retrieval layer
Semantic search against ChromaDB with confidence scoring
"""
import os
from typing import List, Tuple

# Only import langchain components if not using mock mode
if os.getenv("LLM_PROVIDER", "").lower() != "mock":
    from langchain_core.documents import Document

from config import config
from ingestion import get_embeddings, get_vector_store


def retrieve_documents(
    query: str,
    top_k: int = None,
    score_threshold: float = None,
) -> List[Tuple[any, float]]:
    """
    Retrieve top-k relevant document chunks for a query.

    Returns a list of (Document, relevance_score) tuples.
    Scores are cosine similarities normalized to [0, 1].
    """
    if os.getenv("LLM_PROVIDER", "").lower() == "mock":
        # Mock retrieval - return simulated results
        mock_docs = [
            MockDocument("Our return policy allows you to return items within 30 days of purchase. Items must be in original condition with tags attached.", {"source": "policies.pdf", "page": 1}),
            MockDocument("We offer free standard shipping on orders over $50. Standard shipping takes 3-5 business days.", {"source": "shipping.pdf", "page": 2}),
            MockDocument("Refunds are processed within 5-7 business days after we receive your returned item.", {"source": "policies.pdf", "page": 3}),
        ]
        return [(doc, 0.85 - i * 0.1) for i, doc in enumerate(mock_docs[:top_k or 3])]

    if top_k is None:
        top_k = config.TOP_K_RESULTS
    if score_threshold is None:
        score_threshold = config.SIMILARITY_THRESHOLD

    embeddings = get_embeddings()
    vector_store = get_vector_store(embeddings)

    results = vector_store.similarity_search_with_relevance_scores(
        query, k=top_k
    )

    # Filter by threshold
    filtered = [(doc, score) for doc, score in results if score >= score_threshold]

    return filtered


class MockDocument:
    """Mock document class for demo purposes."""
    def __init__(self, content: str, metadata: dict = None):
        self.page_content = content
        self.metadata = metadata or {}


def build_context(docs_with_scores) -> str:
    """
    Combine retrieved chunks into a single context string for the LLM.
    Each chunk is labeled with its source and page number.
    """
    if not docs_with_scores:
        return ""

    parts = []
    for i, (doc, score) in enumerate(docs_with_scores, 1):
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "?")
        parts.append(
            f"[Chunk {i} | Source: {source} | Page: {page} | Relevance: {score:.2f}]\n"
            f"{doc.page_content.strip()}"
        )
    return "\n\n---\n\n".join(parts)


def compute_confidence(docs_with_scores) -> float:
    """
    Compute an overall confidence score for the retrieval result.

    Formula: weighted average of top scores, penalized by count.
    Returns a value in [0, 1].
    """
    if not docs_with_scores:
        return 0.0

    scores = [s for _, s in docs_with_scores]
    # Weighted mean: higher-ranked chunks get more weight
    weights = [1 / (i + 1) for i in range(len(scores))]
    weighted_sum = sum(s * w for s, w in zip(scores, weights))
    total_weight = sum(weights)
    return round(weighted_sum / total_weight, 4)
