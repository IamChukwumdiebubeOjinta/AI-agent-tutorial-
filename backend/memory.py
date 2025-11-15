"""
Memory management for conversation history and context
"""
from typing import Dict, List, Optional
from datetime import datetime
import uuid

from models import Message
from config import MAX_CONVERSATIONS, MAX_MESSAGES_PER_CONVERSATION


class MemoryManager:
    """Manages conversation history and context"""

    def __init__(
        self,
        max_conversations: int = MAX_CONVERSATIONS,
        max_messages_per_conversation: int = MAX_MESSAGES_PER_CONVERSATION
    ):
        self.conversations: Dict[str, List[Message]] = {}
        self.metadata: Dict[str, Dict] = {}
        self.max_conversations = max_conversations
        self.max_messages_per_conversation = max_messages_per_conversation

    def create_conversation(self, system_prompt: Optional[str] = None) -> str:
        """Create a new conversation and return its ID"""
        conversation_id = str(uuid.uuid4())
        self.conversations[conversation_id] = []
        self.metadata[conversation_id] = {
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat(),
            "system_prompt": system_prompt
        }

        # Add system message if provided
        if system_prompt:
            system_message = Message(
                role="system",
                content=system_prompt,
                timestamp=datetime.now().isoformat()
            )
            self.conversations[conversation_id].append(system_message)

        # Cleanup old conversations if limit exceeded
        if len(self.conversations) > self.max_conversations:
            oldest_id = min(
                self.metadata.keys(),
                key=lambda k: self.metadata[k]["created_at"]
            )
            del self.conversations[oldest_id]
            del self.metadata[oldest_id]

        return conversation_id

    def add_message(self, conversation_id: str, message: Message):
        """Add a message to a conversation"""
        if conversation_id not in self.conversations:
            raise ValueError(f"Conversation {conversation_id} not found")

        message.timestamp = datetime.now().isoformat()
        self.conversations[conversation_id].append(message)
        self.metadata[conversation_id]["updated_at"] = datetime.now().isoformat()

        # Trim old messages if limit exceeded (keep system message)
        if len(self.conversations[conversation_id]) > self.max_messages_per_conversation:
            messages = self.conversations[conversation_id]
            system_msgs = [m for m in messages if m.role == "system"]
            other_msgs = [m for m in messages if m.role != "system"]

            keep_count = self.max_messages_per_conversation - len(system_msgs)
            self.conversations[conversation_id] = system_msgs + other_msgs[-keep_count:]

    def get_conversation(self, conversation_id: str) -> List[Message]:
        """Get all messages in a conversation"""
        if conversation_id not in self.conversations:
            raise ValueError(f"Conversation {conversation_id} not found")
        return self.conversations[conversation_id]

    def get_conversation_context(self, conversation_id: str) -> List[Dict]:
        """Get conversation context in OpenAI API format"""
        messages = self.get_conversation(conversation_id)
        return [{"role": msg.role, "content": msg.content} for msg in messages]

    def get_system_prompt(self, conversation_id: str) -> Optional[str]:
        """Get system prompt for a conversation"""
        if conversation_id in self.metadata:
            return self.metadata[conversation_id].get("system_prompt")
        return None

    def list_conversations(self) -> List[str]:
        """List all conversation IDs"""
        return list(self.conversations.keys())

    def delete_conversation(self, conversation_id: str):
        """Delete a conversation"""
        if conversation_id in self.conversations:
            del self.conversations[conversation_id]
            del self.metadata[conversation_id]
