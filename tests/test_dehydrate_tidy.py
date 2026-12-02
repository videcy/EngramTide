"""脱水带旧记忆 / unresolved 过期 / 每日碎片合并。"""

import uuid
from datetime import datetime, timezone

import httpx
import numpy as np
import pytest

import config
import core.memory_store as ms
from core import consolidator, dehydrator
from core.memory_store import Memory, init_db, insert_memory, list_active_memories

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
EMB = np.array([1.0, 0.0], dtype=np.float32)


@pytest.fixture(autouse=True)
def setup_db(monkeypatch, tmp_path):
    monkeypatch.setattr("core.memory_store.DB_PATH", tmp_path / "tidy.db")
    ms._connection = None
    init_db()
    from core.vector_index import reset_cache
    reset_cache()
    yield
    ms.close_db()


def _mem(content, *, type="episodic", created="2026-11-20 10:00:00", unresolved=False,
         arousal=0.3, conv="c1", access_count=0, last_accessed="", origin="dehydrate"):
    m = Memory(
        memory_id=str(uuid.uuid4()), type=type, content=content, arousal=arousal,
        created_at=created, last_accessed=last_accessed or created,
        access_count=access_count, embedding=EMB, source_conv_id=conv,
        unresolved=unresolved, origin=origin,
    )
    insert_memory(m)
    return m


class _Resp:
    status_code = 200
    request = None
    text = ""

    def __init__(self, content):
        self._d = {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}

    def json(self):
        return self._d


@pytest.fixture
def fake_llm(monkeypatch):
    calls = []

    def install(content):
        async def fake_post(self, url, headers=None, json=None):
            calls.append(json)
            return _Resp(content)
        monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
        return calls
    return install


@pytest.fixture
def fake_embed(monkeypatch):
    async def emb(text):
        return EMB
    monkeypatch.setattr(dehydrator, "embed_text", emb)
    monkeypatch.setattr(consolidator, "embed_text", emb)


# ── 1. 脱水带旧记忆 ──

@pytest.mark.asyncio
async def test_existing_memories_sent_to_llm(fake_llm, fake_embed):
    _mem("她还没报名黑客松", unresolved=True)
    calls = fake_llm("[]")
    await dehydrator._dehydrate_segment([{"role": "user", "content": "报好啦"}], "c")
    user_msg = calls[0]["messages"][1]["content"]
    assert "已有记忆" in user_msg
    assert "[episodic，未完成] 她还没报名黑客松" in user_msg


@pytest.mark.asyncio
async def test_context_can_be_disabled(fake_llm, fake_embed, monkeypatch):
    monkeypatch.setattr(config, "DEHYDRATE_CONTEXT_K", 0)
    _mem("旧记忆")
    calls = fake_llm("[]")
    await dehydrator._dehydrate_segment([{"role": "user", "content": "hi"}], "c")
    assert "已有记忆" not in calls[0]["messages"][1]["content"]


@pytest.mark.asyncio
async def test_context_failure_falls_back(fake_llm, monkeypatch):
    async def broken(text):
        raise RuntimeError("embedding down")
    monkeypatch.setattr(dehydrator, "embed_text", broken)
    _mem("旧记忆")
    calls = fake_llm("[]")
    assert await dehydrator._dehydrate_segment([{"role": "user", "content": "hi"}], "c") == []
    assert "已有记忆" not in calls[0]["messages"][1]["content"]


# ── 2. unresolved 过期 ──

def test_expire_stale_unresolved():
    old = _mem("旧的没做完", unresolved=True, created="2026-11-10 10:00:00")
    fresh = _mem("新的没做完", unresolved=True, created="2026-11-28 10:00:00")
    worry = _mem("她担心考试", type="emotional", unresolved=True, created="2026-11-10 10:00:00")
    recalled = _mem("最近被想起", unresolved=True, created="2026-11-10 10:00:00",
                    access_count=1, last_accessed="2026-11-29T10:00:00+00:00")

    assert ms.expire_stale_unresolved(14, now=NOW) == 1
    state = {m.memory_id: m.unresolved for m in list_active_memories()}
    assert state[old.memory_id] is False
    assert state[fresh.memory_id] is True
    assert state[worry.memory_id] is True
    assert state[recalled.memory_id] is True
    assert ms.get_memory(old.memory_id).content == "旧的没做完"  # 只清标记


def test_expire_disabled():
    _mem("x", unresolved=True, created="2026-01-01 00:00:00")
    assert ms.expire_stale_unresolved(0, now=NOW) == 0


# ── 3. 每日碎片合并 ──

def _day(n, **kw):
    return [_mem(f"碎片{i}", **kw) for i in range(n)]


def test_groups_need_more_than_min(monkeypatch):
    _day(5)
    _day(4, conv="c2")
    groups = consolidator.find_daily_fragment_groups(list_active_memories(), now=NOW)
    assert len(groups) == 1 and len(groups[0]) == 5


def test_groups_exclude_protected():
    _day(4)
    _mem("强情绪", arousal=0.7)
    _mem("没做完", unresolved=True)
    _mem("已是摘要", origin="consolidate")
    _mem("别的类型", type="semantic")
    _mem("太新", created="2026-11-30 10:00:00")
    assert consolidator.find_daily_fragment_groups(list_active_memories(), now=NOW) == []


@pytest.mark.asyncio
async def test_merge_daily_end_to_end(fake_llm, fake_embed, monkeypatch):
    monkeypatch.setattr(config, "DAILY_MERGE_ENABLED", True)
    monkeypatch.setattr(consolidator, "utc_now", lambda: NOW)
    olds = _day(5)
    keep = _mem("强情绪", arousal=0.8)
    fake_llm('["上午做了A和B", "晚上做了C"]')

    report = await consolidator.merge_daily_fragments()

    assert (report.groups, report.merged, report.created) == (1, 5, 2)
    active = {m.content: m for m in list_active_memories()}
    assert set(active) == {"上午做了A和B", "晚上做了C", "强情绪"}
    assert active["上午做了A和B"].origin == "consolidate"
    assert active["上午做了A和B"].created_at.startswith("2026-11-20")

    # 撤回：恢复后重新可见
    from engramtide.api import EngramTide
    EngramTide(validate_config=False).restore_archived([olds[0].memory_id])
    assert any(m.memory_id == olds[0].memory_id for m in list_active_memories())
    assert keep.memory_id in {m.memory_id for m in list_active_memories()}


@pytest.mark.asyncio
async def test_merge_disabled_by_default(fake_llm):
    _day(5)
    calls = fake_llm('["x"]')
    report = await consolidator.merge_daily_fragments()
    assert report.groups == 0 and calls == []


@pytest.mark.asyncio
async def test_merge_bad_llm_output_keeps_originals(fake_llm, fake_embed, monkeypatch):
    monkeypatch.setattr(config, "DAILY_MERGE_ENABLED", True)
    monkeypatch.setattr(consolidator, "utc_now", lambda: NOW)
    _day(5)
    fake_llm("不是 JSON")
    report = await consolidator.merge_daily_fragments()
    assert report.skipped == 1 and len(list_active_memories()) == 5
