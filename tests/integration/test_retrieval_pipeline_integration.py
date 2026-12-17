
from pathlib import Path
import math

import pytest

from src.ingestion.pdf_loader import load_pdf
from src.ingestion.chunking import chunk_documents
from src.ingestion.embeddings import GeminiEmbeddingModel, embed_chunks
from src.vector_store.chroma_store import ChromaVectorStore
from src.retrieval.retriever import Retriever
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.retrieval_pipeline import RetrievalPipeline


@pytest.fixture(scope="module")
def real_reranker():
    """Load the real reranker model once for integration tests."""

    return CrossEncoderReranker()

@pytest.mark.integration
@pytest.mark.api
def test_real_retrieval_pipeline(tmp_path, real_reranker):
    """Verify the complete retrieval pipeline using real components."""

    project_root = Path(__file__).resolve().parents[2]

    pdf_path = (
        project_root
        / "knowledge_base"
        / "machine_learning"
        / "books"
        / "HOML_2nd_Edition_TF2.pdf"
    )

    documents = load_pdf(
        pdf_path,
        document_id="homl-2nd-edition",
        track="machine_learning",
        edition="2nd",
    )

    chunks = chunk_documents(documents)

    sample_chunks = [
        chunk
        for chunk in chunks
        if 35 <= chunk.metadata["page"] <= 65
    ]

    assert len(sample_chunks) >= 20

    embedding_model = GeminiEmbeddingModel()

    embeddings = embed_chunks(
        sample_chunks,
        embedding_model,
        batch_size=100,
    )

    vector_store = ChromaVectorStore(
        persist_directory=tmp_path / "integration_chroma_db",
    )

    stored_count = vector_store.add_embeddings(
        sample_chunks,
        embeddings,
    )

    assert stored_count == len(sample_chunks)
    assert vector_store.count() == len(sample_chunks)

    retriever = Retriever(
        embedding_model=embedding_model,
        vector_store=vector_store,
    )

    pipeline = RetrievalPipeline(
        retriever=retriever,
        reranker=real_reranker,
    )

    query = "What are the main challenges of machine learning?"

    results = pipeline.retrieve(
        query,
        candidate_k=20,
        top_n=5,
        where={"document_id": "homl-2nd-edition"},
    )

    assert len(results) == 5

    scores = [score for _, score in results]

    assert all(math.isfinite(score) for score in scores)
    assert scores == sorted(scores, reverse=True)
    assert all(
    document.metadata["document_id"] == "homl-2nd-edition"
    for document, _ in results
)
