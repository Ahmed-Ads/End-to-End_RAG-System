from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class EvidenceItem(BaseModel):
    """Represent one quoted passage linked to a generated source citation."""
    
    model_config = ConfigDict(extra="forbid")
    
    source_index: int = Field(
        gt=0,
        description="The one-based index of the cited source.",
    )
    
    quote: str = Field(
        min_length=1,
        description="An exact quotation copied from the corresponding source.",
    )
    
    @field_validator("quote")
    @classmethod
    def validate_quote(cls, value: str) -> str:
        """Reject quotations containing only whitespace."""
        if not value.strip():
            raise ValueError("Quote cannot be empty")

        return value
    
class StructuredGeneration(BaseModel):
    """Define the structured response expected from Gemini."""
    
    model_config = ConfigDict(extra="forbid")
    
    answer: str = Field(
        min_length=1,
        description= "The grounded answer with [Source N] citations.",
    )
    evidence: list[EvidenceItem] = Field(
        default_factory=list,
        description="Exact supporting quotations for cited sources.",
    )
    
    @field_validator("answer")
    @classmethod
    def validate_answers(cls, value:str) -> str:
        """Reject answers containing only whitespace."""
        if not value.strip():
            raise ValueError("Answer cannot be empty")

        return value.strip()
    
    @model_validator(mode="after")
    def validate_unique_sources(self) -> "StructuredGeneration":
        """Allow at most one evidence quotation per source."""
        indices = [
            item.source_index
            for item in self.evidence
        ]

        if len(indices) != len(set(indices)):
            raise ValueError("Each source can have only one evidence item")

        return self