from pathlib import Path

from langchain_community.document_loaders import (
    PyPDFLoader,
    PyMuPDFLoader,
)

#  --- Project Configurations ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]

BOOKS_DIR = (
    PROJECT_ROOT / "knowledge_base" / "machine_learning" / "books"
)

TEST_PAGES = [0, 1, 4, 9, 19, 49, 99]


# --- Discover PDF Files ---

pdf_files = sorted(
    path
    for path in BOOKS_DIR.iterdir()
    if path.is_file() and path.suffix.lower() == ".pdf"
)

print(f"Found {len(pdf_files)} PDF files")

if not pdf_files:
    raise FileNotFoundError(
        f"No PDF files found in: {BOOKS_DIR}"
    )


# --- Load and Compare Documents ---

for pdf_path in pdf_files:

    print("\n" + "=" * 60)
    print(f"Book: {pdf_path.name}")
    print("=" * 60)

    # Load using PyPDF
    pypdf_docs = PyPDFLoader(str(pdf_path)).load()

    # Load using PyMuPDF
    pymupdf_docs = PyMuPDFLoader(str(pdf_path)).load()

    print(f"PyPDFLoader pages: {len(pypdf_docs)}")
    print(f"PyMuPDFLoader pages: {len(pymupdf_docs)}")
    
    # --- Compare Text Extraction ---
    print("\n--- Extraction Comparison ---")

    for page_number in TEST_PAGES:

        if page_number >= len(pypdf_docs):
            continue

        if page_number >= len(pymupdf_docs):
            continue

        pypdf_text = pypdf_docs[page_number].page_content
        pymupdf_text = pymupdf_docs[page_number].page_content

        print(f"\nPage {page_number + 1}")

        print(f"PyPDFLoader: {len(pypdf_text)} characters")
        print(f"PyMuPDFLoader: {len(pymupdf_text)} characters")
    
    # --- Inspect Extracted Text ---
    if len(pymupdf_docs) > 49:

        sample_doc = pymupdf_docs[49]

        print("\n--- Text Preview ---")
        print(sample_doc.page_content[:500])

        # --- Inspect Metadata ---

        print("\n--- Original Metadata ---")
        print(sample_doc.metadata)
        
        # --- Inspect Document Structure ---

        print("\n--- Document Type ---")
        print(type(sample_doc))

        print("\n--- Document Content Length ---")
        print(len(sample_doc.page_content))

    # --- Basic Validation ---
    non_empty_pages = sum(
        bool(doc.page_content.strip())
        for doc in pymupdf_docs
    )

    total_characters = sum(
        len(doc.page_content)
        for doc in pymupdf_docs
    )

    print("\n--- Validation Summary ---")
    print(f"Total pages: {len(pymupdf_docs)}")
    print(f"Pages containing text: {non_empty_pages}")
    print(f"Empty pages: {len(pymupdf_docs) - non_empty_pages}")
    print(f"Total extracted characters: {total_characters}")

    if len(pypdf_docs) != len(pymupdf_docs):
        print("WARNING: Page counts do not match!")

    elif non_empty_pages == 0:
        print("WARNING: No text was extracted!")

    else:
        print("PDF loading verification passed.")
