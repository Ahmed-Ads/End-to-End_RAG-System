from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    """Define and validate the incoming chat request."""
    
    query: str = Field(
        min_length=1,
        max_length=4000,
        description="The user's question."
    )
    
    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        """Reject queries containing only whitespace."""
        if not value.strip():
            raise ValueError("Query cannot be empty")
        
        return value
    

class SourceSchema(BaseModel):
    """Define the structure of a source in the API response."""
    
    source_index: int = Field(gt=0)
    document_id: str 
    source: str
    passage: str
    page: int | None = Field(default=None, ge=1)
    section: str | None = None
    quote: str | None = None
    
    
class ChatResponse(BaseModel):
    """Define the structure of the chat API response."""
    
    answer: str
    sources: list[SourceSchema]