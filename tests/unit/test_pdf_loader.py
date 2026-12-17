
from pathlib import Path

import pytest

from src.ingestion.pdf_loader import load_pdf


PROJECT_ROOT = Path(__file__).resolve().parents[2]

BOOKS_DIR = PROJECT_ROOT / "knowledge_base" / "machine_learning" / "books"


@pytest.mark.parametrize(
    "filename, expected_pages, document_id, edition",
    [
        ("HOML_2nd_Edition_TF2.pdf", 510, "homl-2nd-edition", "2nd"),
        ("HOML_3rd_Edition.PDF", 1144, "homl-3rd-edition", "3rd"),
    ],
)
def test_load_pdf(filename, expected_pages, document_id, edition):

    pdf_path = BOOKS_DIR / filename

    assert pdf_path.is_file(), f"PDF file not found: {pdf_path}"

    documents = load_pdf(
        pdf_path=pdf_path,
        document_id=document_id,
        track="machine_learning",
        source_type="book",
        edition=edition,
    )

    # Test 1: Document count
    assert len(documents) == expected_pages

    # Test 2: Metadata consistency
    for document in documents:
        assert document.metadata["document_id"] == document_id
        assert document.metadata["track"] == "machine_learning"
        assert document.metadata["source_type"] == "book"
        assert document.metadata["edition"] == edition
        assert document.metadata["content_hash"].startswith("sha256:")

        assert "source" in document.metadata
        assert "page" in document.metadata

    # Test 3: Original page numbering
    actual_pages = [doc.metadata["page"] for doc in documents]

    assert actual_pages == list(range(expected_pages))

    # Test 4: Same content hash across all pages
    hashes = {doc.metadata["content_hash"] for doc in documents}

    assert len(hashes) == 1
