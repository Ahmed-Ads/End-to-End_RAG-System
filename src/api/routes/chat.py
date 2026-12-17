import re

from pathlib import PureWindowsPath

from fastapi import APIRouter, Depends

from src.api.dependencies import get_chat_service
from src.api.schemas.chat import ChatRequest, ChatResponse
from src.application.chat_service import ChatService



router = APIRouter(
    prefix="/chat",
    tags=["Chat"],
)


@router.post(
    "",
    response_model=ChatResponse,
)
def chat(
    request: ChatRequest,
    chat_service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    """Handle a chat request and return the answer with supporting sources."""
    
    result = chat_service.chat(query=request.query)
    
    answer = re.sub(
        r"\[Source (\d+)\]",
        r"[\1]",
        result.answer,
    )
    
    return ChatResponse(
        answer=answer,
        sources=[
            {
                "source_index": index,
                "document_id": source.document_id,
                "source": PureWindowsPath(source.source).name,
                "passage": source.passage,
                "page": source.page,
                "section": source.section,
                "quote": source.quote,
            }
            for index, source in enumerate(result.sources, start=1)
        ],
    )