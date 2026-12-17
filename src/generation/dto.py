from dataclasses import dataclass, field

from langchain_core.documents import Document

@dataclass(frozen=True)
class GenerationEvidence:
    """Represent a validated quotation linked to a context document."""
    
    source_index: int
    quote: str


@dataclass(frozen=True)
class GenerationResult:
    """Represent a generated answer and its context documents."""
    
    answer: str
    context_documents: list[Document]
    evidence: list[GenerationEvidence] = field(default_factory=list)