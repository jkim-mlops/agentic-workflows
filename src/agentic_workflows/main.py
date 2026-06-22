from agent_framework import Message as AFMessage, Content as AFContent
from fastapi import FastAPI, HTTPException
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


# Agent Framework finish_reason -> Anthropic stop_reason
_STOP_REASON: dict[str, StopReason] = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "content_filter": "refusal",
}


def _sse(event) -> str:
    return f"event: {event.type}\ndata: {event.model_dump_json()}\n\n"


def _to_block(c) -> dict | None:
    """Map an agent_framework Content to an Anthropic content block."""
    if c.type == "text":
        return {"type": "text", "text": c.text or ""}
    if c.type == "text_reasoning":
        return {"type": "thinking", "thinking": c.text or ""}
    if c.type == "function_call":
        args = c.arguments
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except (json.JSONDecodeError, TypeError):
                args = {}
        return {
            "type": "tool_use",
            "id": c.call_id,
            "name": c.name,
            "input": args or {},
        }
    return None


def _from_block(b: dict) -> AFContent | None:
    """Map an Anthropic content block to an agent_framework Content."""
    t = b.get("type")
    if t == "text":
        return AFContent.from_text(b.get("text", ""))
    if t == "tool_use":
        return AFContent.from_function_call(
            b["id"], b["name"], arguments=b.get("input") or {}
        )
    if t == "tool_result":
        return AFContent.from_function_result(b["tool_use_id"], result=b.get("content"))
    return None


class MessagesRequest(BaseModel):
    """The subset of the Anthropic /v1/messages request body we consume."""

    messages: list[dict]
    system: str | None = None
    stream: bool = False
    model: str | None = None
    max_tokens: int | None = None


def _to_inputs(req: MessagesRequest) -> list[AFMessage]:
    """Cast an Anthropic-shaped request into agent_framework AgentRunInputs."""
    inputs: list[AFMessage] = []
    if req.system:
        inputs.append(
            AFMessage(role="system", contents=[AFContent.from_text(req.system)])
        )
    for m in req.messages:
        content = m.get("content")
        if isinstance(content, str):
            contents = [AFContent.from_text(content)]
        else:
            contents = [c for b in (content or []) if (c := _from_block(b))]
        inputs.append(AFMessage(role=m.get("role", "user"), contents=contents))
    return inputs


BASE_URL = "http://localhost:8000"
MODEL = "mlx-community/Llama-3.2-3B-Instruct-4bit"

app = FastAPI()
client = AnthropicClient(
    model=MODEL,
    api_key="not-needed",
    base_url=BASE_URL,
)


def get_weather(
    location: Annotated[str, "The location to get the weather for."],
) -> str:
    """Get the weather for a given location."""
    conditions = ["sunny", "cloudy", "rainy", "stormy"]
    return f"The weather in {location} is {conditions[randint(0, 3)]} with a high of {randint(10, 30)}°C."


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
async def create_message(req: MessagesRequest):
    stream = req.stream
    inputs = _to_inputs(req)
    agent = client.as_agent(
        name="WeatherAgent",
        instructions="You are a helpful weather assistant.",
        tools=get_weather,
    )
    if stream:

        async def sse():
            yield _sse(
                RawMessageStartEvent(
                    type="message_start",
                    message=Message(
                        id="msg_proxy",
                        type="message",
                        role="assistant",
                        model=req.model or MODEL,
                        content=[],
                        stop_reason=None,
                        stop_sequence=None,
                        usage=Usage(input_tokens=0, output_tokens=0),
                    ),
                )
            )
            yield _sse(
                RawContentBlockStartEvent(
                    type="content_block_start",
                    index=0,
                    content_block=TextBlock(type="text", text=""),
                )
            )

            stop_reason: StopReason = "end_turn"
            async for chunk in agent.run(inputs, stream=stream):
                if chunk.text:
                    yield _sse(
                        RawContentBlockDeltaEvent(
                            type="content_block_delta",
                            index=0,
                            delta=TextDelta(type="text_delta", text=chunk.text),
                        )
                    )
                if chunk.continuation_token is not None:
                    stop_reason = "pause_turn"
                elif chunk.finish_reason is not None:
                    stop_reason = _STOP_REASON.get(str(chunk.finish_reason), "end_turn")

            yield _sse(RawContentBlockStopEvent(type="content_block_stop", index=0))
            yield _sse(
                RawMessageDeltaEvent(
                    type="message_delta",
                    delta=MessageDelta(stop_reason=stop_reason, stop_sequence=None),
                    usage=MessageDeltaUsage(output_tokens=0),
                )
            )
            yield _sse(RawMessageStopEvent(type="message_stop"))

        return StreamingResponse(sse(), media_type="text/event-stream")
    else:
        response = await agent.run(inputs, stream=stream)

        if response.continuation_token is not None:
            stop_reason = "pause_turn"
        else:
            stop_reason = _STOP_REASON.get(str(response.finish_reason), "end_turn")

        msgs = response.messages or []
        if not isinstance(msgs, (list, tuple)):
            msgs = [msgs]
        content = [
            block
            for m in msgs
            if str(m.role) == "assistant"
            for c in (m.contents or [])
            if (block := _to_block(c)) is not None
        ]
        if not content:
            content = [{"type": "text", "text": response.text or ""}]

        usage = response.usage_details or {}
        return {
            "id": response.response_id or "msg_proxy",
            "type": "message",
            "role": "assistant",
            "model": req.model or MODEL,
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {
                "input_tokens": usage.get("input_token_count") or 0,
                "output_tokens": usage.get("output_token_count") or 0,
            },
        }
