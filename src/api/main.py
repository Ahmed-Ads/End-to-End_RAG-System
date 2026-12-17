from contextlib import asynccontextmanager
from collections.abc import AsyncGenerator
import logging

from langchain_core.documents import Document

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from src.config.settings import Settings
from src.ingestion.embeddings import GeminiEmbeddingModel
from src.vector_store.chroma_store import ChromaVectorStore
from src.retrieval.retriever import Retriever
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.retrieval_pipeline import RetrievalPipeline
from src.generation.generator import GeminiGenerator
from src.application.chat_service import ChatService
from src.application.exceptions import ChatServiceError
from src.api.routes.chat import router as chat_router
from src.config.logging_config import configure_logging

settings = Settings()
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Initialize and manage application resources."""
        
    configure_logging(settings.log_level)
    
    embedding_model = GeminiEmbeddingModel(
        model=settings.embedding_model,
        google_api_key=settings.google_api_key,
    )
    
    vector_store = ChromaVectorStore(
        persist_directory=settings.chroma_persist_directory,
        collection_name=settings.chroma_collection_name,
    )
    
    retriever = Retriever(
        embedding_model=embedding_model,
        vector_store=vector_store
    )
    
    reranker = CrossEncoderReranker(
        model_name=settings.reranker_model,
    )
    
    reranker.rerank(
        "warm-up",
        [Document(page_content="warm-up")],
        top_n=1,
    )
        
    retrieval_pipeline = RetrievalPipeline(
        retriever=retriever,
        reranker=reranker,
    )
    
    generator = GeminiGenerator(
        model=settings.generation_model,
        google_api_key=settings.google_api_key,
        max_output_tokens=settings.max_output_tokens,
        max_context_tokens=settings.max_context_tokens,
        max_input_tokens=settings.max_input_tokens,
        model_context_window_tokens=settings.model_context_window_tokens,
        safety_margin_tokens=settings.safety_margin_tokens,
        timeout_seconds=settings.timeout_seconds,
        max_retries=settings.max_retries,
    )
    
    chat_service = ChatService(
        retrieval_pipeline=retrieval_pipeline,
        generator=generator,
    )
    
    app.state.chat_service = chat_service
    
    yield
    

app = FastAPI(
    title="RAG API",
    lifespan=lifespan
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["POST"],
    allow_headers=["Content-Type"]
)

logger = logging.getLogger(__name__)

@app.exception_handler(ChatServiceError)
async def handle_chat_service_error(
    request: Request,
    exc: ChatServiceError,
) -> JSONResponse:
    """Return a safe response for chat service failures."""

    logger.warning(
        "Chat service failure | error_type=%s",
        type(exc).__name__,
    )

    return JSONResponse(
        status_code=503,
        content={
            "detail": "The chat service is temporarily unavailable."
        },
    )


@app.exception_handler(Exception)
async def handle_unexpected_error(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    """Log unexpected errors and return a safe server response."""

    logger.error(
        "Unexpected application error | error_type=%s",
        type(exc).__name__,
    )

    return JSONResponse(
        status_code=500,
        content={
            "detail": "An unexpected server error occurred."
        },
    )


app.include_router(chat_router)

