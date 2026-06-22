import pytest
from anthropic import AsyncAnthropic
import os
import httpx

BASE_URL = os.environ.get("BASE_URL", "http://localhost:8080")


@pytest.fixture()
def client() -> AsyncAnthropic:
    with httpx.Client(base_url=BASE_URL) as c:
        try:
            response = c.get("/health")
            result = response.json()
            if not result.get("status") == "healthy":
                pytest.skip("Server is not healthy")
        except httpx.ConnectError:
            pytest.skip("Cannot connect to server")
    return AsyncAnthropic(base_url=f"{BASE_URL}/v1", api_key="not-needed")
