"""Context-aware Infant FFR Neurodevelopment RAG Chatbot endpoints."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter
from pydantic import BaseModel, Field, field_validator
from api.validation import SESSION_PATTERN

from api.state import get_services

router = APIRouter(prefix="/api", tags=["chat"])


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    session_id: str = Field(..., min_length=16, max_length=128, pattern=SESSION_PATTERN)
    report_context: Optional[str] = Field(default=None, max_length=10000)


    @field_validator("question")
    @classmethod
    def nonblank_question(cls, value):
        if not value.strip():
            raise ValueError("Question must not be blank.")
        return value.strip()


class ResetRequest(BaseModel):
    session_id: str = Field(..., min_length=16, max_length=128, pattern=SESSION_PATTERN)


@router.post("/chat")
def chat_endpoint(req: ChatRequest):
    svc = get_services()
    return svc.chatbot.ask(
        question=req.question.strip(),
        session_id=req.session_id,
        report_context=req.report_context,
    )


@router.post("/chat/reset")
def reset_chat_endpoint(req: ResetRequest):
    get_services().chatbot.reset_session(req.session_id)
    return {"status": "reset", "session_id": req.session_id}
