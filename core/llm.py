"""
LLM 请求分发。

- http：原样 POST 到 OpenAI-compatible /v1/chat/completions。
- claude_cli：调本机 `claude -p`，把结果包装成同样形状的 httpx.Response，
  调用方的状态码判断、choices 解析、finish_reason 检查都不用改。
"""

import asyncio
import json
import os
from typing import Any

import httpx

import config


def _split_messages(messages: list[dict[str, Any]]) -> tuple[str, str]:
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    rest = [m for m in messages if m["role"] != "system"]
    if len(rest) == 1:
        return system, rest[0]["content"]
    # 多轮历史（core/chat.py）压成一段文本
    return system, "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in rest)


async def _claude_cli(url: str, payload: dict[str, Any]) -> httpx.Response:
    request = httpx.Request("POST", url)
    system, prompt = _split_messages(payload["messages"])
    cli = config.CLAUDE_CLI_PATH
    env = dict(os.environ)
    # systemd 下 PATH 很短，claude 脚本靠 `env node` 启动，node 和它在同一目录
    if os.sep in cli:
        env["PATH"] = f"{os.path.dirname(cli)}{os.pathsep}{env.get('PATH', '')}"
    args = [
        cli, "-p",
        "--model", config.CLAUDE_CLI_MODEL,
        "--system-prompt", system,
        "--tools", "",
        "--strict-mcp-config",
        "--no-session-persistence",
        "--disable-slash-commands",
        "--output-format", "json",
    ]
    proc = await asyncio.create_subprocess_exec(
        *args,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd="/tmp",
        env=env,
    )
    try:
        out, err = await asyncio.wait_for(
            proc.communicate(prompt.encode()), config.CLAUDE_CLI_TIMEOUT_SECONDS
        )
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        raise
    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        return httpx.Response(502, text=(err or out).decode(errors="replace")[:500], request=request)
    if proc.returncode != 0 or data.get("is_error"):
        return httpx.Response(502, text=str(data.get("result") or err.decode(errors="replace"))[:500],
                              request=request)
    finish = "length" if data.get("stop_reason") == "max_tokens" else "stop"
    body = {"choices": [{"message": {"role": "assistant", "content": data.get("result", "")},
                         "finish_reason": finish}]}
    return httpx.Response(200, json=body, request=request)


async def post_chat(client: httpx.AsyncClient, url: str, headers: dict[str, str],
                    payload: dict[str, Any]) -> httpx.Response:
    if config.LLM_BACKEND == "claude_cli":
        return await _claude_cli(url, payload)
    return await client.post(url, headers=headers, json=payload)
