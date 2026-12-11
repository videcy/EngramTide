"""记忆树（Nest 的 Arbor Memoria）用的只读接口。

GET /tree/memories → 当前所有有效记忆的 JSON 数组，字段同 export_memories。
只读，必须带 Bearer 令牌；没配令牌时 server 不注册这个路由。
"""

from __future__ import annotations

import hmac
from typing import Awaitable, Callable

from mcp.server.transport_security import (
    TransportSecurityMiddleware,
    TransportSecuritySettings,
)
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from engramtide.service import MemoryService

TREE_MEMORIES_PATH = "/tree/memories"

Handler = Callable[[Request], Awaitable[Response]]


def build_tree_handler(
    get_service: Callable[[], MemoryService],
    *,
    security: TransportSecuritySettings | None,
    token: str,
) -> Handler:
    guard = TransportSecurityMiddleware(security)

    async def tree_memories(request: Request) -> Response:
        rejected = await guard.validate_request(request, is_post=False)
        if rejected is not None:
            return rejected
        supplied = request.headers.get("authorization", "")
        if not hmac.compare_digest(supplied, f"Bearer {token}"):
            return Response("Unauthorized", status_code=401)
        return JSONResponse(get_service().export_memories())

    return tree_memories
