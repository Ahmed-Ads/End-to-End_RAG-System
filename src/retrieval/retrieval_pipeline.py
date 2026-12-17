
import logging
import time

from langchain_core.documents import Document

from src.retrieval.retriever import Retriever
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.exceptions import RetrievalError

logger = logging.getLogger(__name__)

class RetrievalPipeline:
    """Coordinate candidate retrieval and document reranking."""
    
    def __init__(
        self,
        retriever: Retriever,
        reranker: CrossEncoderReranker,
        )-> None:
        """Initialize the pipeline with its required components."""

        if not isinstance(retriever, Retriever):
            raise TypeError("retriever must be a Retriever")

        if not isinstance(reranker, CrossEncoderReranker):
            raise TypeError("reranker must be a CrossEncoderReranker")

        
        self.retriever = retriever
        self.reranker = reranker
        
    def retrieve(
        self, 
        query: str,
        *,
        candidate_k: int = 10,
        top_n: int = 5,
        where: dict | None = None,
    ) -> list[tuple[Document, float]]:
        """Retrieve candidates and return the highest-ranked documents."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")

        if (
            not isinstance(candidate_k, int)
            or isinstance(candidate_k, bool)
            or candidate_k <= 0
        ):
            raise ValueError("candidate_k must be a positive integer")

        if (
            not isinstance(top_n, int)
            or isinstance(top_n, bool)
            or top_n <= 0
        ):
            raise ValueError("top_n must be a positive integer")

        if top_n > candidate_k:
            raise ValueError("top_n cannot be greater than candidate_k")
        
        search_start = time.perf_counter()
        
        try:
            retrieved_results = self.retriever.retrieve(
                query=query,
                k=candidate_k,
                where=where,
            )
        except Exception as exc:
            raise RetrievalError(
                "Failed to retrieve candidate documents"
            ) from exc

        search_duration = time.perf_counter() - search_start
        
        logger.info(
            "Candidate retrieval completed in %.2f seconds (%d candidates)",
            search_duration,
            len(retrieved_results),
        )
        
        if not retrieved_results:
            return []

        documents = [
            document
            for document, _ in retrieved_results
        ]

        rerank_start = time.perf_counter()

        try:
            reranked_results = self.reranker.rerank(
                query=query,
                documents=documents,
                top_n=top_n,
            ) 
            
        except Exception as exc:
            raise RetrievalError(
                "Failed to rerank retrieved documents"
            ) from exc
            
        rerank_duration = time.perf_counter() - rerank_start
        
        logger.info(
            "Document reranking completed in %.2f seconds (%d results)",
            rerank_duration,
            len(reranked_results),
        )
        
        return reranked_results