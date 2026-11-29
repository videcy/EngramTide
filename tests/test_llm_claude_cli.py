import json
import os
import stat

import httpx
import pytest

import config
from core import llm


def _fake_cli(tmp_path, body: dict, code: int = 0) -> str:
    path = tmp_path / "claude"
    path.write_text(
        "#!/bin/sh\ncat > /dev/null\n"
        f"echo '{json.dumps(body)}'\nexit {code}\n"
    )
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


@pytest.fixture
def cli_backend(monkeypatch):
    monkeypatch.setattr(config, "LLM_BACKEND", "claude_cli")
    return monkeypatch


PAYLOAD = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]}


async def test_success_maps_to_openai_shape(cli_backend, tmp_path):
    cli_backend.setattr(config, "CLAUDE_CLI_PATH",
                        _fake_cli(tmp_path, {"result": "[]", "stop_reason": "end_turn"}))
    async with httpx.AsyncClient() as client:
        resp = await llm.post_chat(client, "http://x", {}, PAYLOAD)
    assert resp.status_code == 200
    choice = resp.json()["choices"][0]
    assert choice["message"]["content"] == "[]"
    assert choice["finish_reason"] == "stop"


async def test_max_tokens_maps_to_length(cli_backend, tmp_path):
    cli_backend.setattr(config, "CLAUDE_CLI_PATH",
                        _fake_cli(tmp_path, {"result": "[", "stop_reason": "max_tokens"}))
    async with httpx.AsyncClient() as client:
        resp = await llm.post_chat(client, "http://x", {}, PAYLOAD)
    assert resp.json()["choices"][0]["finish_reason"] == "length"


async def test_error_returns_non_200(cli_backend, tmp_path):
    cli_backend.setattr(config, "CLAUDE_CLI_PATH",
                        _fake_cli(tmp_path, {"is_error": True, "result": "auth failed"}, code=1))
    async with httpx.AsyncClient() as client:
        resp = await llm.post_chat(client, "http://x", {}, PAYLOAD)
    assert resp.status_code == 502
    assert "auth failed" in resp.text
