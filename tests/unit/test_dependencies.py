from unittest.mock import Mock

from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from src.api.dependencies import get_chat_service
from src.application.chat_service import ChatService


def test_get_chat_service_returns_service_from_app_state():
    """Return the shared ChatService stored in application state."""
    app = FastAPI()
    chat_service = Mock(spec=ChatService)
    app.state.chat_service = chat_service

    @app.get("/test")
    def test_endpoint(service: ChatService = Depends(get_chat_service)):
        return {"result": service is chat_service}

    response = TestClient(app).get("/test")

    assert response.status_code == 200
    assert response.json() == {"result": True}