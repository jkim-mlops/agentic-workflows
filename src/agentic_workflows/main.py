from agent_framework import Message as AFMessage, Content as AFContent
from anthropic import AsyncAnthropic
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from typing import Annotated
from agent_framework.anthropic import AnthropicClient
from pydantic import BaseModel
from anthropic.types import (
    Message,
    RawMessageStartEvent,
    RawContentBlockStartEvent,
    RawContentBlockDeltaEvent,
    RawContentBlockStopEvent,
    RawMessageDeltaEvent,
    RawMessageStopEvent,
    TextBlock,
    TextDelta,
    Usage,
    MessageDeltaUsage,
    StopReason,
)
from anthropic.types.raw_message_delta_event import Delta as MessageDelta
from random import randint
from starlette.status import HTTP_503_SERVICE_UNAVAILABLE
import httpx
import json


BASE_URL = "http://localhost:8000"
MODEL = "mlx-community/Llama-3.2-3B-Instruct-4bit"

app = FastAPI()
agent_client = AnthropicClient(
    model=MODEL,
    api_key="not-needed",
    base_url=BASE_URL,
)
proxy_client = AsyncAnthropic(base_url=BASE_URL)



def get_weather(
    location: Annotated[str, "The location to get the weather for."],
) -> str:
    """Get the weather for a given location."""
    conditions = ["sunny", "cloudy", "rainy", "stormy"]
    return f"The weather in {location} is {conditions[randint(0, 3)]} with a high of {randint(10, 30)}°C."


@app.get("/")
async def root():
    return {"app": "Agentic proxy"}


@app.get("/v1/health")
async def health():
    with httpx.Client(base_url=BASE_URL) as c:
        try:
            response = c.get("/health")
            return response.json()
        except Exception:
            raise HTTPException(
                status_code=HTTP_503_SERVICE_UNAVAILABLE, detail="unhealthy: {e}"
            )


@app.post("/v1/messages")
async def create_message(request: Request):
    body = await request.body()
    agent = agent_client.as_agent(
        name="WeatherAgent",
        instructions="You are a helpful weather assistant.",
        tools=get_weather,
    )

