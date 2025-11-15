"""
AI Assistant with OpenAI GPT API Integration
Main FastAPI application with endpoints
"""
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional
from datetime import datetime
import json

from models import Message, ChatRequest, ConversationResponse
from memory import MemoryManager
from ai_service import generate_openai_response
from config import (
    CORS_ORIGINS,
    CORS_ALLOW_CREDENTIALS,
    CORS_ALLOW_METHODS,
    CORS_ALLOW_HEADERS,
    AVAILABLE_MODELS,
    HOST,
    PORT
)

# Initialize FastAPI app
app = FastAPI(title="AI Assistant API (OpenAI)", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=CORS_ALLOW_CREDENTIALS,
    allow_methods=CORS_ALLOW_METHODS,
    allow_headers=CORS_ALLOW_HEADERS,
)

# Global memory manager instance
memory_manager = MemoryManager()


# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/")
async def root():
    """API health check"""
    return {
        "status": "online",
        "service": "AI Assistant API (OpenAI)",
        "version": "1.0.0",
        "models_available": AVAILABLE_MODELS,
        "endpoints": {
            "chat": "/chat",
            "conversations": "/conversations",
            "conversation_detail": "/conversations/{conversation_id}"
        }
    }


@app.post("/chat")
async def chat(request: ChatRequest):
    """
    Main chat endpoint with streaming support using OpenAI API
    """
    # Create or get conversation
    conversation_id = request.conversation_id
    if not conversation_id:
        conversation_id = memory_manager.create_conversation(request.system_prompt)
    elif conversation_id not in memory_manager.conversations:
        raise HTTPException(status_code=404, detail="Conversation not found")

    # Add user message to memory
    user_message = Message(role="user", content=request.message)
    memory_manager.add_message(conversation_id, user_message)

    # Get conversation context
    context = memory_manager.get_conversation_context(conversation_id)

    if request.stream:
        # Streaming response
        async def event_generator():
            full_response = ""

            # Send conversation_id first
            yield f"data: {json.dumps({'type': 'conversation_id', 'conversation_id': conversation_id})}\n\n"

            # Send model info
            yield f"data: {json.dumps({'type': 'model', 'model': request.model})}\n\n"

            try:
                # Stream the OpenAI API response
                async for chunk in generate_openai_response(
                    context,
                    stream=True,
                    max_tokens=request.max_tokens,
                    model=request.model,
                    temperature=request.temperature
                ):
                    full_response += chunk
                    yield f"data: {json.dumps({'type': 'content', 'content': chunk})}\n\n"

                # Save assistant response to memory
                assistant_message = Message(role="assistant", content=full_response)
                memory_manager.add_message(conversation_id, assistant_message)

                # Send completion signal
                yield f"data: {json.dumps({'type': 'done'})}\n\n"

            except Exception as e:
                yield f"data: {json.dumps({'type': 'error', 'error': str(e)})}\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no"
            }
        )
    else:
        # Non-streaming response
        try:
            full_response = ""
            async for chunk in generate_openai_response(
                context,
                stream=False,
                max_tokens=request.max_tokens,
                model=request.model,
                temperature=request.temperature
            ):
                full_response += chunk

            # Save assistant response to memory
            assistant_message = Message(role="assistant", content=full_response)
            memory_manager.add_message(conversation_id, assistant_message)

            return {
                "conversation_id": conversation_id,
                "response": full_response,
                "model": request.model,
                "timestamp": datetime.now().isoformat()
            }
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))


@app.get("/conversations")
async def list_conversations():
    """List all conversations"""
    conversations = []
    for conv_id in memory_manager.list_conversations():
        messages = memory_manager.get_conversation(conv_id)
        metadata = memory_manager.metadata[conv_id]
        conversations.append({
            "conversation_id": conv_id,
            "message_count": len(messages),
            "created_at": metadata["created_at"],
            "updated_at": metadata["updated_at"],
            "preview": messages[-1].content[:100] if messages else ""
        })

    return {"conversations": conversations}


@app.get("/conversations/{conversation_id}")
async def get_conversation(conversation_id: str):
    """Get a specific conversation"""
    try:
        messages = memory_manager.get_conversation(conversation_id)
        metadata = memory_manager.metadata[conversation_id]

        return ConversationResponse(
            conversation_id=conversation_id,
            messages=messages,
            created_at=metadata["created_at"],
            updated_at=metadata["updated_at"]
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.delete("/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str):
    """Delete a conversation"""
    try:
        memory_manager.delete_conversation(conversation_id)
        return {"message": "Conversation deleted successfully"}
    except Exception:
        raise HTTPException(status_code=404, detail="Conversation not found")


@app.post("/conversations")
async def create_conversation(system_prompt: Optional[str] = None):
    """Create a new conversation"""
    conversation_id = memory_manager.create_conversation(system_prompt)
    return {
        "conversation_id": conversation_id,
        "created_at": memory_manager.metadata[conversation_id]["created_at"]
    }


@app.get("/models")
async def list_models():
    """List available OpenAI models with descriptions"""
    return {
        "models": [
            {
                "id": "gpt-4o",
                "name": "GPT-4o",
                "description": "Most advanced model, multimodal capabilities",
                "context_window": 128000,
                "cost_per_1k_tokens": {"input": 0.0025, "output": 0.01}
            },
            {
                "id": "gpt-4o-mini",
                "name": "GPT-4o Mini",
                "description": "Fast and affordable, great for most tasks",
                "context_window": 128000,
                "cost_per_1k_tokens": {"input": 0.00015, "output": 0.0006}
            },
            {
                "id": "gpt-4-turbo",
                "name": "GPT-4 Turbo",
                "description": "Previous flagship model, very capable",
                "context_window": 128000,
                "cost_per_1k_tokens": {"input": 0.01, "output": 0.03}
            },
            {
                "id": "gpt-3.5-turbo",
                "name": "GPT-3.5 Turbo",
                "description": "Fast and economical for simple tasks",
                "context_window": 16385,
                "cost_per_1k_tokens": {"input": 0.0005, "output": 0.0015}
            }
        ]
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT)
