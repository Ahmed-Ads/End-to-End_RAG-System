import logging

from langchain_core.documents import Document

from src.retrieval.retrieval_pipeline import RetrievalPipeline
from src.generation.generator import GeminiGenerator
from src.application.dto import Source, ChatResponse
from src.application.exceptions import ChatServiceError
from src.generation.exceptions import GenerationError
from src.retrieval.exceptions import RetrievalError
from src.monitoring.performance import PerformanceMonitor

logger = logging.getLogger(__name__)
class ChatService:
    """Coordinate the RAG workflow for chat requests."""
    
    def __init__(
        self,
        retrieval_pipeline: RetrievalPipeline,
        generator: GeminiGenerator,
    )-> None:
        """Initialize the chat service with its dependencies."""
        
        if not isinstance(retrieval_pipeline, RetrievalPipeline):
            raise TypeError("retrieval_pipeline must be a RetrievalPipeline")

        if not isinstance(generator, GeminiGenerator):
            raise TypeError("generator must be a GeminiGenerator")
        
        self.retrieval_pipeline = retrieval_pipeline
        self.generator = generator
        
    def chat(self, query: str) -> ChatResponse:
        """Process a query and return an answer with its supporting sources."""
        
        monitor = PerformanceMonitor()

        try:
            if not isinstance(query, str):
                raise TypeError("Query must be a string")

            if not query.strip():
                raise ValueError("Query cannot be empty")
            
            logger.info("Processing chat request")              
            
            with monitor.measure("retrieval"):
                try:
                    retrieved_results = self.retrieval_pipeline.retrieve(
                        query=query
                    )
                except RetrievalError as exc:
                    raise ChatServiceError(
                        "Chat retrieval failed"
                    ) from exc
                    
                        
            documents = [
                document 
                for document, _ in retrieved_results
            ]
            
            with monitor.measure("generation"):    
                try:
                    generation_result = self.generator.generate(
                        query=query,
                        documents=documents,
                    )
                except (GenerationError, ValueError, RuntimeError) as exc:
                    logger.error(
                        "Generation failed. Exception type: %s",
                        type(exc).__name__,
                    )
                    raise ChatServiceError(
                        "Chat generation failed"
                    ) from exc
            
            evidence_by_source = {
                item.source_index: item.quote
                for item in generation_result.evidence
            }
            
            try:
                sources = [
                    self._build_source(
                        document=document,
                        quote=evidence_by_source.get(index),
                    )
                    for index, document in enumerate(generation_result.context_documents, start=1)
                ]
            except ValueError as exc:
                raise ChatServiceError(
                    "Chat source validation failed"
                ) from exc
                    
            
            return ChatResponse(
                        answer=generation_result.answer,
                        sources=sources,
                    )
        finally:
            monitor.log_report()
                    
                    
    def _build_source(
        self,
        document: Document,
        quote: str | None = None
        ) -> Source:
        """Validate document metadata and build its source reference."""
        
        metadata = document.metadata
        
        document_id = metadata.get("document_id")
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("Document metadata must contain a valid document_id")

        source = metadata.get("source")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Document metadata must contain a valid source")

        page = metadata.get("page")
        if page is not None:
            if not isinstance(page, int) or isinstance(page, bool) or page < 0:
                raise ValueError("Document metadata page must be a non-negative integer")

            page += 1

        section = metadata.get("section")
        if section is not None:
            if not isinstance(section, str) or not section.strip():
                raise ValueError("Document metadata section must be a non-empty string")

        if quote is not None and quote not in document.page_content:
            raise ValueError("Quote must exist in the source passage")
        
        return Source(
            document_id=document_id,
            source=source,
            passage=document.page_content,
            page=page,
            section=section,
            quote=quote,
        )