from pathlib import Path

import pymupdf
from langchain_core.documents import Document
from .hashing import calculate_file_hash

def load_pdf(
    pdf_path: str | Path,
    *,
    document_id: str,
    track: str,
    source_type: str="book",
    edition: str | None = None,
    ) -> list[Document]:
    """Load PDF pages into LangChain documents with project metadata."""
    
    pdf_path = Path(pdf_path)
    
    if not pdf_path.is_file():
        raise FileNotFoundError(
            f"PDF file not found {pdf_path}"
        )
        
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(
            f"Expected a PDF file, got {pdf_path.suffix}"
        )
        
    content_hash = calculate_file_hash(pdf_path)
    
    metadata = {
        "track": track,
        "document_id": document_id,
        "source_type": source_type,
        "content_hash": content_hash
        }
        
    if edition is not None:
        metadata["edition"] = edition
        
    documents = []
    
    with pymupdf.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf):
            page_metadata= {
                **metadata,
                "source": str(pdf_path),
                "page": page_number,
            }
    
            documents.append(
                Document(
                    page_content=page.get_text("text"),
                    metadata=page_metadata
                )
            )
        
        
    return documents

