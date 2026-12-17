import math
from numbers import Real

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder


class CrossEncoderReranker:
    """Rerank retrieved documents using a cross-encoder model."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        *,
        device: str | None = None,
        max_length: int = 512,
    ) -> None:
        """Initialize the cross-encoder reranking model."""
        
        
        self.model = CrossEncoder(
            model_name, 
            device=device,
            max_length=max_length
        )
        
    def rerank(
        self,
        query: str,
        documents: list[Document],
        *,
        top_n: int = 5,
    ) -> list[tuple[Document, float]]:
        """Rank documents by relevance to a query."""
        
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty")
        
        if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n <= 0:
            raise ValueError("top_n must be a positive integer")
        
        if not documents:
            return []
        
        
        if any(
            not isinstance(document, Document)
            or not document.page_content
            or not document.page_content.strip()
            for document in documents
        ):
            raise ValueError("Every document must contain valid text")
        
        pairs = [
            (query, document.page_content)
            for document in documents
        ]
        
        
        scores = self.model.predict(pairs)
        
        if len(scores) != len(documents):
            raise RuntimeError(
                "Number of scores does not match number of documents"
            )

        for score in scores:
            if (
                not isinstance(score, Real)
                or isinstance(score, bool)
                or not math.isfinite(float(score))
            ):
                raise RuntimeError("Model returned an invalid relevance score")

        ranked_results = sorted(
            zip(documents, scores),
            key= lambda item: float(item[1]),
            reverse=True 
        )
        
        
        return [
            (document, float(score))
            for document, score in ranked_results[:top_n]
        ]