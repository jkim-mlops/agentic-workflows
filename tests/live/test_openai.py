from openai import AsyncOpenAI
import pytest


@pytest.mark.asyncio
async def test_chat_completions(client: AsyncOpenAI):
    r = await client.chat.completions.create(
        model="mlx-community/Llama-3.2-3B-Instruct-4bit",
        messages=[{"role": "user", "content": "Hi!"}],
    )
    assert len(r.choices) > 0
    response = r.choices[0].message.content
    assert response
    print(f"\n{response}")
