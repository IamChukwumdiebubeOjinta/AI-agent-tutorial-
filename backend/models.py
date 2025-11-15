"""
Pydantic models for AI Assistant API
"""
from pydantic import BaseModel, Field
from typing import List, Optional


class Message(BaseModel):
    """Represents a single message in a conversation"""
    role: str  # 'user', 'assistant', or 'system'
    content: str
    timestamp: Optional[str] = None


class ChatRequest(BaseModel):
    """Request model for chat endpoint"""
    message: str
    conversation_id: Optional[str] = None
    stream: bool = True
    max_tokens: Optional[int] = 1000
    model: str = Field(default="gpt-4o")  # gpt-4o, gpt-4o-mini, gpt-4-turbo, gpt-3.5-turbo
    temperature: float = 0.7
    system_prompt: Optional[str] = None


class ConversationResponse(BaseModel):
    """Response model for conversation details"""
    conversation_id: str
    messages: List[Message]
    created_at: str
    updated_at: str
