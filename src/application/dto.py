from dataclasses import dataclass

@dataclass(frozen=True)
class Source:
    """Represent a context passage and its supporting quotation."""
    
    document_id: str
    source: str
    passage: str
    page: int | None = None
    section: str | None = None
    quote: str | None = None

@dataclass(frozen=True)
class ChatResponse:
    """Represent the complete response returned by the chat service."""
    
    answer: str
    sources: list[Source]
    
