
from collections import Counter
from pathlib import Path
from statistics import mean, median

from src.ingestion.pdf_loader import load_pdf
from src.ingestion.chunking import chunk_documents


PROJECT_ROOT = Path(__file__).resolve().parents[1]

BOOKS_DIR = (
    PROJECT_ROOT
    / "knowledge_base"
    / "machine_learning"
    / "books"
)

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


def analyze_page_distribution(chunks):

    chunks_per_page = Counter(
        chunk.metadata["page"]
        for chunk in chunks
    )

    print("\n[Top 10 Pages by Chunk Count]")

    for page, count in chunks_per_page.most_common(10):
        print(f"Page {page + 1}: {count} chunks")


def inspect_chunk_samples(chunks, small_limit=300):

    print("\n[5 Smallest Chunks]")

    smallest_chunks = sorted(
        chunks,
        key=lambda chunk: len(chunk.page_content),
    )[:5]

    for chunk in smallest_chunks:
        page = chunk.metadata["page"] + 1
        size = len(chunk.page_content)

        print(f"\nPage: {page} | Size: {size}")
        print("-" * 50)
        print(chunk.page_content[:500])

    print("\n[5 Representative Chunks: 600-999 chars]")

    normal_chunks = [
        chunk for chunk in chunks
        if 600 <= len(chunk.page_content) < 1000
    ]

    normal_chunks = sorted(
        normal_chunks,
        key=lambda chunk: len(chunk.page_content),
    )

    if not normal_chunks:
        print("No chunks found in this size range.")
        return

    for chunk in normal_chunks[:5]:
        page = chunk.metadata["page"] + 1
        size = len(chunk.page_content)

        print(f"\nPage: {page} | Size: {size}")
        print("-" * 50)
        print(chunk.page_content[:500])


def analyze_book(book: dict) -> None:

    pdf_path = BOOKS_DIR / book["filename"]

    print("\n" + "=" * 65)
    print(f"BOOK: {book['filename']}")
    print("=" * 65)

    pages = load_pdf(
        pdf_path=pdf_path,
        document_id=book["document_id"],
        track="machine_learning",
        source_type="book",
        edition=book["edition"],
    )

    non_empty_pages = [
        page for page in pages
        if page.page_content.strip()
    ]

    chunks = chunk_documents(pages)

    if not chunks:
        print("No chunks were generated.")
        return

    chunk_lengths = [
        len(chunk.page_content)
        for chunk in chunks
    ]

    chunks_per_page = Counter(
        chunk.metadata["page"]
        for chunk in chunks
    )

    total_pages = len(pages)
    empty_pages = total_pages - len(non_empty_pages)

    print("\n[Document Statistics]")
    print(f"Total pages: {total_pages}")
    print(f"Pages with text: {len(non_empty_pages)}")
    print(f"Empty pages: {empty_pages}")

    print("\n[Chunk Statistics]")
    print(f"Total chunks: {len(chunks)}")
    print(f"Total chunk characters: {sum(chunk_lengths):,}")
    print(f"Average chunk size: {mean(chunk_lengths):.2f}")
    print(f"Median chunk size: {median(chunk_lengths):.2f}")
    print(f"Smallest chunk: {min(chunk_lengths)}")
    print(f"Largest chunk: {max(chunk_lengths)}")

    print("\n[Chunk Size Distribution]")
    print(f"Below 300 chars: {sum(size < 300 for size in chunk_lengths)}")
    print(f"300-599 chars: {sum(300 <= size < 600 for size in chunk_lengths)}")
    print(f"600-999 chars: {sum(600 <= size < 1000 for size in chunk_lengths)}")
    print(f"1000 chars: {sum(size == 1000 for size in chunk_lengths)}")

    print("\n[Chunks Per Page]")
    print(f"Pages that produced chunks: {len(chunks_per_page)}")
    print(f"Average chunks per page: {mean(chunks_per_page.values()):.2f}")
    print(f"Minimum chunks per page: {min(chunks_per_page.values())}")
    print(f"Maximum chunks per page: {max(chunks_per_page.values())}")

    analyze_page_distribution(chunks)

    inspect_chunk_samples(chunks)

    inspect_small_chunk_neighbors(chunks)
    
    print("\n[Validation]")
    print(
        "All chunks within configured size:",
        all(size <= 1000 for size in chunk_lengths),
    )
    print(
        "All chunk IDs unique:",
        len({chunk.metadata["chunk_id"] for chunk in chunks})
        == len(chunks),
    )
    print(
        "All chunks have source page metadata:",
        all("page" in chunk.metadata for chunk in chunks),
    )

def inspect_small_chunk_neighbors(chunks, limit=10):

    print("\n[Small Chunks and Their Neighbors]")

    grouped_chunks = {}

    for chunk in chunks:
        page = chunk.metadata["page"]
        grouped_chunks.setdefault(page, []).append(chunk)

    small_chunks = sorted(
        [
            chunk for chunk in chunks
            if len(chunk.page_content) < 300
        ],
        key=lambda chunk: len(chunk.page_content),
    )[:limit]

    for chunk in small_chunks:

        page = chunk.metadata["page"]
        page_chunks = grouped_chunks[page]

        index = chunk.metadata["chunk_index"]

        print(
            f"\nPage {page + 1} | "
            f"Chunk ID: {chunk.metadata['chunk_id']} | "
            f"Size: {len(chunk.page_content)}"
        )

        print("-" * 50)
        print("SMALL CHUNK:")
        print(chunk.page_content)

        print("\nOTHER CHUNKS FROM SAME PAGE:")

        for neighbor in page_chunks:
            if neighbor.metadata["chunk_id"] != chunk.metadata["chunk_id"]:
                print(
                    f"\nChunk index: {neighbor.metadata['chunk_index']} | "
                    f"Size: {len(neighbor.page_content)}"
                )
                print(neighbor.page_content[:300])

def main():

    for book in BOOKS:
        analyze_book(book)


if __name__ == "__main__":
    main()
