"""
OpenAI API integration and response generation
"""
from typing import List, Dict, AsyncGenerator
from openai import AsyncOpenAI

from config import OPENAI_API_KEY, DEFAULT_MODEL, DEFAULT_MAX_TOKENS, DEFAULT_TEMPERATURE


# Initialize OpenAI client
openai_client = AsyncOpenAI(api_key=OPENAI_API_KEY)


async def generate_openai_response(
    messages: List[Dict],
    stream: bool = True,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE
) -> AsyncGenerator[str, None]:
    """
    Generate AI response using OpenAI API

    Args:
        messages: List of message dictionaries in OpenAI format
        stream: Whether to stream the response
        max_tokens: Maximum tokens in response
        model: OpenAI model to use
        temperature: Sampling temperature

    Yields:
        Response text chunks (if streaming) or full response (if not streaming)
    """
    try:
        if stream:
            # Streaming response
            stream_response = await openai_client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                stream=True
            )

            async for chunk in stream_response:
                if chunk.choices[0].delta.content is not None:
                    yield chunk.choices[0].delta.content
        else:
            # Non-streaming response
            response = await openai_client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                stream=False
            )
            yield response.choices[0].message.content

    except Exception as e:
        yield f"Error generating response: {str(e)}"
