from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.vector_store.chroma_store import ChromaVectorStore

class Retriever:
    """Coordinate query embedding and vector search."""

    def __init__(self, embedding_model: Embeddings, vector_store: ChromaVectorStore) -> None:
        """Initialize the retriever with its required components."""
        
        if not isinstance(embedding_model, Embeddings):
            raise TypeError("embedding_model must implement Embeddings")

        if not isinstance(vector_store, ChromaVectorStore):
            raise TypeError("vector_store must be a ChromaVectorStore")
        
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        
    def retrieve(
        self,
        query: str,
        *,
        k: int = 20,
        where: dict | None = None, 
        ) -> list[tuple[Document, float]]:
        """Retrieve the most relevant chunks for a text query."""
        
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty")
        
        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise ValueError("k must be a positive integer")
        
        query_embedding = self.embedding_model.embed_query(query)
        
        return self.vector_store.search_by_embedding(
            query_embedding=query_embedding,
            k=k,
            where=where
        )