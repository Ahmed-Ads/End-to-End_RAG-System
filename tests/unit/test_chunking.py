
import pytest

from langchain_core.documents import Document

from src.ingestion.chunking import chunk_documents


def create_documents():
    return [
        Document(
            page_content=(
                "Machine learning is a field of artificial intelligence. "
                * 30
            ),
            metadata={
                "document_id": "homl-2nd-edition",
                "track": "machine_learning",
                "source_type": "book",
                "content_hash": "sha256:abc123",
                "edition": "2nd",
                "source": "HOML_2nd_Edition_TF2.pdf",
                "page": 10,
            },
        ),
        Document(
            page_content="   \n   ",
            metadata={
                "document_id": "homl-2nd-edition",
                "content_hash": "sha256:abc123",
                "page": 11,
            },
        ),
    ]


def test_chunk_documents_returns_chunks():

    chunks = chunk_documents(create_documents())

    assert len(chunks) > 1


def test_chunks_respect_maximum_size():

    chunks = chunk_documents(
        create_documents(),
        chunk_size=300,
        chunk_overlap=50,
    )

    assert all(len(chunk.page_content) <= 300 for chunk in chunks)


def test_metadata_is_preserved():

    chunks = chunk_documents(create_documents())

    for chunk in chunks:
        assert chunk.metadata["document_id"] == "homl-2nd-edition"
        assert chunk.metadata["track"] == "machine_learning"
        assert chunk.metadata["source_type"] == "book"
        assert chunk.metadata["content_hash"] == "sha256:abc123"
        assert chunk.metadata["edition"] == "2nd"
        assert chunk.metadata["source"] == "HOML_2nd_Edition_TF2.pdf"
        assert chunk.metadata["page"] == 10


def test_chunk_ids_are_unique():

    chunks = chunk_documents(create_documents())

    chunk_ids = [chunk.metadata["chunk_id"] for chunk in chunks]

    assert len(chunk_ids) == len(set(chunk_ids))


def test_chunk_indexes_are_sequential():

    chunks = chunk_documents(create_documents())

    indexes = [chunk.metadata["chunk_index"] for chunk in chunks]

    assert indexes == list(range(len(chunks)))


def test_empty_documents_are_ignored():

    documents = [
        Document(page_content="   \n  ", metadata={})
    ]

    assert chunk_documents(documents) == []


def test_empty_input_returns_empty_list():

    assert chunk_documents([]) == []


@pytest.mark.parametrize(
    "chunk_size, chunk_overlap",
    [
        (0, 0),
        (-1, 0),
        (100, -1),
        (100, 100),
        (100, 150),
    ],
)
def test_invalid_chunking_configuration(chunk_size, chunk_overlap):

    with pytest.raises(ValueError):
        chunk_documents(
            create_documents(),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
def test_missing_document_id_raises_error():

    document = Document(
        page_content="Some meaningful text.",
        metadata={
            "content_hash": "sha256:abc123",
        },
    )

    with pytest.raises(ValueError, match="document_id"):
        chunk_documents([document])


def test_missing_content_hash_raises_error():

    document = Document(
        page_content="Some meaningful text.",
        metadata={
            "document_id": "homl-2nd-edition",
        },
    )

    with pytest.raises(ValueError, match="content_hash"):
        chunk_documents([document])
        
        

def test_conflicting_content_hashes_raise_error():
    """Reject documents sharing an ID but having different content hashes."""

    documents = [
        Document(
            page_content="First document content.",
            metadata={
                "document_id": "homl-2nd-edition",
                "content_hash": "sha256:abc123",
            },
        ),
        Document(
            page_content="Second document content.",
            metadata={
                "document_id": "homl-2nd-edition",
                "content_hash": "sha256:xyz789",
            },
        ),
    ]

    with pytest.raises(ValueError, match="Conflicting content hashes"):
        chunk_documents(documents)



def test_multiple_documents_have_independent_chunk_indexes():
    """Verify that each document has its own sequential chunk indexes."""

    documents = [
        Document(
            page_content="Machine learning content. " * 30,
            metadata={
                "document_id": "book-1",
                "content_hash": "sha256:abc123",
            },
        ),
        Document(
            page_content="Deep learning content. " * 30,
            metadata={
                "document_id": "book-2",
                "content_hash": "sha256:xyz789",
            },
        ),
    ]

    chunks = chunk_documents(
        documents,
        chunk_size=100,
        chunk_overlap=20,
    )

    for document_id in ("book-1", "book-2"):
        document_chunks = [
            chunk for chunk in chunks
            if chunk.metadata["document_id"] == document_id
        ]

        indexes = [
            chunk.metadata["chunk_index"]
            for chunk in document_chunks
        ]

        assert len(indexes) > 1
        assert indexes == list(range(len(indexes)))

