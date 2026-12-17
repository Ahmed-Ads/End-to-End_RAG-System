from fastapi import Request

from src.application.chat_service import ChatService

def get_chat_service(request: Request) -> ChatService:
    """Retrieve the shared chat service from the application state."""
    
    return request.app.state.chat_service