from collections import defaultdict

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

def chunk_documents(
    documents: list[Document],
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:
    """Split documents into chunks while preserving and validating metadata."""
    
    if chunk_size is None or chunk_size <= 0:
        raise ValueError("chunk_size must be not None and greater than zero")
    
    if chunk_overlap is None or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be Not None, non-negative and smaller than chunk_size"
        )
        
    if not documents:
        return []
    
    valid_documents = [
        document 
        for document in documents
        if document.page_content and document.page_content.strip()
    ]
    
    if not valid_documents:
        return []
    
    document_hashes = {}
    
    for document in valid_documents:
        for field in ("document_id", "content_hash"):
            value = document.metadata.get(field)
            
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"Every document must have a valid {field} in its metadata"
                )
            
        document_id = document.metadata["document_id"]
        content_hash = document.metadata["content_hash"]
        
        existing_hash = document_hashes.setdefault(
            document_id,
            content_hash
        )
        
        if existing_hash != content_hash:
            raise ValueError(
                f"Conflicting content hashes found for document_id: {document_id}"
            )
            
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", " ", ""],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        add_start_index=True,
    )
    
    chunks = splitter.split_documents(valid_documents)
    
    chunk_counters = defaultdict(int)
    
    for chunk in chunks:
        document_id = chunk.metadata["document_id"]
        content_hash = chunk.metadata["content_hash"]
        
        chunk_index = chunk_counters[document_id]
        
        chunk.metadata.update({
            "chunk_id": f"{document_id}:{content_hash}:chunk-{chunk_index:05d}",
            "chunk_index": chunk_index,
        })
        
        chunk_counters[document_id] += 1
        
        
    return chunks