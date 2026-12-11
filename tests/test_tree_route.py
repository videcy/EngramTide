"""记忆树只读接口：令牌校验、Host 校验、返回内容。"""

import httpx
import pytest
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.routing import Route

from engramtide.tree import TREE_MEMORIES_PATH, build_tree_handler

LOCAL = TransportSecuritySettings(
    enable_dns_rebinding_protection=True,
    allowed_hosts=["127.0.0.1:*", "localhost:*", "[::1]:*"],
    allowed_origins=["http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*"],
)
MEMORIES = [{"memory_id": "m1", "content": "一起听 Good Day", "decay_weight": 0.9, "tags": ["我们"]}]


class FakeService:
    def export_memories(self):
        return MEMORIES


def make_client(base="http://127.0.0.1:8765"):
    handler = build_tree_handler(lambda: FakeService(), security=LOCAL, token="secret")
    app = Starlette(routes=[Route(TREE_MEMORIES_PATH, handler, methods=["GET"])])
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=base)


@pytest.mark.asyncio
async def test_returns_memories_with_token():
    async with make_client() as client:
        resp = await client.get(TREE_MEMORIES_PATH, headers={"Authorization": "Bearer secret"})
    assert resp.status_code == 200
    assert resp.json() == MEMORIES


@pytest.mark.asyncio
@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong"}, {"Authorization": "secret"}])
async def test_rejects_missing_or_wrong_token(headers):
    async with make_client() as client:
        resp = await client.get(TREE_MEMORIES_PATH, headers=headers)
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_rejects_foreign_host():
    async with make_client(base="http://evil.example") as client:
        resp = await client.get(TREE_MEMORIES_PATH, headers={"Authorization": "Bearer secret"})
    assert resp.status_code != 200
