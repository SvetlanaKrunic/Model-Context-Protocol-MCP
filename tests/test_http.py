from collections.abc import Iterator
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from research_assistant.server import create_http_app, create_server

INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "0"},
    },
}
HEADERS = {"Accept": "application/json, text/event-stream"}


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    app = create_http_app(create_server(tmp_path), "0.0.0.0", "secret-token")
    with TestClient(app) as test_client:
        yield test_client


@pytest.mark.parametrize("authorization", [None, "Bearer wrong", "secret-token"])
def test_rejects_requests_without_the_token(client: TestClient, authorization: str | None) -> None:
    headers = HEADERS if authorization is None else {**HEADERS, "Authorization": authorization}

    response = client.post("/mcp", json=INITIALIZE, headers=headers)

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"


def test_accepts_requests_with_the_token(client: TestClient) -> None:
    headers = {**HEADERS, "Authorization": "Bearer secret-token"}

    response = client.post("/mcp", json=INITIALIZE, headers=headers)

    assert response.status_code == 200
    assert '"serverInfo"' in response.text
