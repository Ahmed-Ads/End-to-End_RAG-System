
"""Ingest PDF books into Chroma with resumable batch processing."""

import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.pdf_loader import load_pdf
from src.ingestion.chunking import chunk_documents
from src.ingestion.embeddings import GeminiEmbeddingModel, embed_chunks
from src.vector_store.chroma_store import ChromaVectorStore


BOOKS_DIR = PROJECT_ROOT / "knowledge_base" / "machine_learning" / "books"
BATCH_SIZE = 10
BATCH_DELAY_SECONDS = 7

BOOKS = [
    {
        "filename": "HOML_2nd_Edition_TF2.pdf",
        "document_id": "homl-2nd-edition",
        "edition": "2nd",
    },
    {
        "filename": "HOML_3rd_Edition.PDF",
        "document_id": "homl-3rd-edition",
        "edition": "3rd",
    },
]


def process_book(book, pdf_path, embedding_model, vector_store):
    """Process one PDF and store only chunks not already in Chroma."""

    pages = load_pdf(
        pdf_path=pdf_path,
        document_id=book["document_id"],
        track="machine_learning",
        source_type="book",
        edition=book["edition"],
    )

    chunks = chunk_documents(pages)

    print(f"Pages loaded: {len(pages)}")
    print(f"Chunks generated: {len(chunks)}")

    stored_count = 0
    skipped_count = 0

    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]

        # Skip chunks that were stored in a previous run.
        chunk_ids = [chunk.metadata["chunk_id"] for chunk in batch]

        existing = vector_store.collection.get(ids=chunk_ids)
        existing_ids = set(existing["ids"])

        pending_chunks = [
            chunk for chunk in batch
            if chunk.metadata["chunk_id"] not in existing_ids
        ]

        skipped = len(batch) - len(pending_chunks)
        skipped_count += skipped

        if not pending_chunks:
            continue

        if stored_count > 0:
            time.sleep(BATCH_DELAY_SECONDS)

        embeddings = embed_chunks(
            pending_chunks,
            embedding_model,
            batch_size=BATCH_SIZE,
        )

        batch_stored = vector_store.add_embeddings(
            pending_chunks,
            embeddings,
            batch_size=BATCH_SIZE,
        )

        stored_count += batch_stored

        print(
            f"Processed {min(start + len(batch), len(chunks))}/{len(chunks)} "
            f"| Stored: {stored_count} | Skipped: {skipped_count}"
        )

    print(f"Stored this run: {stored_count}")
    print(f"Already stored: {skipped_count}")

    return stored_count


def main() -> None:
    """Validate inputs and ingest all configured books."""

    load_dotenv(PROJECT_ROOT / ".env")

    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError("GOOGLE_API_KEY is missing from the environment")

    pdf_paths = []

    for book in BOOKS:
        pdf_path = BOOKS_DIR / book["filename"]

        if not pdf_path.is_file():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        pdf_paths.append(pdf_path)

    vector_store = ChromaVectorStore(
        persist_directory=PROJECT_ROOT / "data" / "chroma",
        collection_name="ml_knowledge_base",
    )

    embedding_model = GeminiEmbeddingModel()

    initial_count = vector_store.count()
    total_stored = 0

    print(f"Initial collection count: {initial_count}")
    print(f"Embedding batch size: {BATCH_SIZE}")
    print(f"Delay between batches: {BATCH_DELAY_SECONDS} seconds")

    for book, pdf_path in zip(BOOKS, pdf_paths):
        print(f"\nProcessing: {book['filename']}")

        total_stored += process_book(
            book,
            pdf_path,
            embedding_model,
            vector_store,
        )

    final_count = vector_store.count()

    print("\n========== Ingestion Summary ==========")
    print(f"Initial collection count: {initial_count}")
    print(f"New chunks stored: {total_stored}")
    print(f"Final collection count: {final_count}")
    print("Ingestion completed.")


if __name__ == "__main__":
    main()