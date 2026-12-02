<div align="center">

# EngramTide

### A long-term memory layer for AI agents — it forgets, and one sentence can bring it back

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![MCP](https://img.shields.io/badge/MCP-Streamable_HTTP-6C47FF)](https://modelcontextprotocol.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22A699.svg)](LICENSE)

[The problem](#the-problem) · [Quick start](#quick-start) · [Integration](#integration) ·
[Inspect and switch off](#inspect-everything-switch-off-anything) · [Design rationale](#why-it-works-this-way)

**English** · [简体中文](README.zh-CN.md)

</div>

---

## The problem

Most agent memory is an append-only vector store plus top-k retrieval: **if it isn't retrieved, it doesn't exist.**

EngramTide gives memories time and state. A memory that has sunk is not deleted — it just
stops making the candidate pool. When you say something related, it comes back **in that
same turn**.

Here is `/debug activation` and `/debug retrieval` output from a single turn:

```text
👤 You: I'm going to rewrite that scraper from last time

📊 Session activations: strong 1 / mild 4 / revived 1 / suppressed 2
  Latest turn:
    [strong|sim=0.61|w 0.08→0.28] Got IP-banned by anti-bot in March; switched to Playwright + residential proxies

--- Latest retrieval score breakdown ---
  [vec=0.61|kw=0.42|w=0.28|→0.155] [episodic] Got IP-banned by anti-bot in March...
```

`w 0.08→0.28` is the whole idea. This memory's weight had decayed to 0.08, below the 0.1
retrieval floor — one turn earlier it could not be found. You mentioned the scraper, and it
came back.

**Not a search box. It actually remembers.**

All of this activation and decay is **pure vector math, with zero LLM calls**. Only topic
splitting and dehydration at the end of a session cost tokens, so plugging EngramTide into
your agent adds no extra API round-trips per turn.

## Quick start

```powershell
git clone https://github.com/videcy/EngramTide.git
cd EngramTide
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env    # fill in your API keys
python main.py
```

You need Python 3.10+, a chat LLM, and an embedding service that speaks the OpenAI
`/v1/embeddings` protocol:

```dotenv
DEEPSEEK_API_KEY=sk-your-actual-key

EMBEDDING_API_KEY=sk-your-embedding-key
EMBEDDING_BASE_URL=https://your-embedding-provider.example.com
EMBEDDING_MODEL=text-embedding-3-small
```

The chat LLM defaults to any OpenAI-compatible endpoint (DeepSeek out of the box). Set
`LLM_BACKEND=claude_cli` to route LLM work through the local `claude -p` CLI instead
(`CLAUDE_CLI_MODEL` defaults to `haiku`), so dehydration runs on an existing Claude
subscription with no separate API key.

On startup EngramTide runs a decay pass and collects surfacing memories. When active
episodic/emotional memories exceed 500 it suggests running `/consolidate preview`.

## Four kinds of memory

| Type | Holds | Lifecycle |
| --- | --- | --- |
| `semantic` | Facts about the user, stable knowledge | Never decays; a new fact can replace an old one |
| `episodic` | Events and experiences | Decays over time; can be reactivated by related context |
| `emotional` | Experiences with valence and arousal | High-arousal memories decay more slowly; similar experiences reinforce |
| `procedural` | Preferences, rules, ways of doing things | Never decays; deduplicated on write |

Facts, events, feelings and habits should not be managed by one blunt rule — every mechanism
in EngramTide starts from this. Writing, decay, activation, retrieval and consolidation all
run per type.

## When new memories disagree with old ones

People change their minds, plans get cancelled, and the agent sometimes hears things wrong.
A memory layer that blindly appends ends up holding both "she hates coffee" and "she drinks
coffee every morning".

On every write, EngramTide recalls the closest existing memories (pure vector math), then
judges each new/old pair in **one batched LLM call** as `duplicate`, `refine`, `update`,
`contradict` or `unrelated`, falling back to rules pair-by-pair if the LLM output is
missing or invalid:

- **duplicate / refine** — reinforce or merge into the existing memory.
- **update** — the new memory supersedes the old one; the old one is archived, not deleted,
  and `undo_supersede` reverses it.
- **contradict** — if the old memory is well-used (`access_count ≥ CONFLICT_PROTECT_ACCESS`)
  it is not overwritten. The pair is held as a pending conflict, surfaced to the agent so it
  can ask the user, and resolved with `/conflicts resolve <n> new|old|both`. Unresolved
  conflicts default to the newer memory after `CONFLICT_PENDING_EXPIRE_DAYS`.
- **attitude flips** on emotional memories damp the old memory's weight instead of erasing it.

`/debug conflicts` shows every judgment from the latest write, including similarity, who
judged it (LLM or rule) and why.

Dehydration also sees the closest existing memories, so it writes "the plan changed" instead
of a second, disconnected memory. Unfinished-task markers on episodic memories expire after
`UNRESOLVED_EXPIRE_DAYS`, and an optional daily merge condenses a day's low-emotion
fragments into one or two summaries.

## Inspect everything, switch off anything

The biggest trust problem in a memory system is "what does it remember, and why did it give
me *this*?"

| Command | Shows |
| --- | --- |
| `/debug retrieval` | Score breakdown of the latest top-k `[vec=\|kw=\|w=\|→]` |
| `/debug activation` | Strong / mild / revived / suppressed counts for the session, plus the latest turn |
| `/debug decay` | Summary of the latest decay pass |
| `/debug surface` | Memories currently surfacing on their own |
| `/debug context` | Token budget usage (estimated / budget / included / dropped) |
| `/debug conflicts` | Conflict judgments from the latest write |
| `/stats` | Memory count, type distribution, 30-day net growth, DB size |
| `/archive <keyword>` | Search archived memories — **archiving is not deleting** |

Every mechanism can be switched off on its own for ablation, and the fallback behaviour is
documented:

| Variable | Default | When off |
| --- | --- | --- |
| `CONTEXT_AWARE_ENABLED` | true | No per-turn semantic activation |
| `TOPIC_SPLIT_ENABLED` | true | No topic splitting; the whole session is dehydrated at once |
| `KEYWORD_CHANNEL_ENABLED` | true | Vector similarity only |
| `MILD_ONCE_PER_SESSION` | true | No per-session cap on mild activation |
| `FTS_ENABLED` | true | Keyword channel falls back to rapidfuzz fuzzy matching over the whole table |
| `ARCHIVE_ENABLED` | true | No cold archiving (the store becomes append-only again) |
| `EPISODIC_DEDUP_ENABLED` | true | Episodic memories are written unconditionally, no near-duplicate reinforcement |
| `CONFLICT_DETECT_ENABLED` | true | Write pipeline is field-for-field identical to the pre-conflict version |
| `CONFLICT_LLM_JUDGE_ENABLED` | true | Rules only; zero extra LLM calls on write |
| `DAILY_MERGE_ENABLED` | **false** | When on, merges a day's low-emotion fragments after `DAILY_MERGE_AFTER_DAYS` (makes LLM calls) |
| `DECAY_LOG_ENABLED` | **false** | When on, logs every decay of every memory (grows the DB considerably) |
| `ACCESS_LOG_ENABLED` | **false** | When on, logs every access event (same caveat) |
| `CONSOLIDATE_AUTO_ENABLED` | **false** | When on, merges near-duplicates on exit (makes LLM calls) |

If something goes wrong you can trace it; if something doesn't help you can turn it off.
That is the bar for running it in production.

## How it works

### The full loop of a conversation

```text
Conversation → topic split & dehydrate → type-aware write (with conflict judgment)
             → decay & surfacing → per-turn contextual activation
             → vector + keyword retrieval → token-budget trimming → reply with memory
```

```mermaid
flowchart TD
    A["Session start"] --> B["Decay pass (pure math)"]
    B --> C["Collect surfacing memories"]
    C --> D["User input"]
    D --> E["Embed"]
    E --> F["Context-aware activation"]
    F --> G["Vector + keyword retrieval"]
    G --> H["Merge surfaced and retrieved"]
    H --> I["Group by type, trim to token budget"]
    I --> J["Inject into agent context and reply"]
    J --> K{"Session over?"}
    K -- "No" --> D
    K -- "Yes" --> L["Split session by topic"]
    L --> M["Dehydrate each segment"]
    M --> N["Recall candidates, judge relations"]
    N --> O["semantic: replace / conflict"]
    N --> P["emotional: reinforce / damp"]
    N --> Q["procedural: dedupe"]
    N --> R["episodic: dedupe / write"]
```

### Activation and revival

- **Per-turn activation engine** — after each user input and before retrieval,
  episodic/emotional memories are activated by cosine similarity: strong (sim >
  `SIMILARITY_HIGH`, +0.2 and counts as an access) or mild (sim > `SIMILARITY_MID`, +0.05,
  not counted). Pure vector math, zero LLM calls.
- **Dormant revival** — a sunk memory (decay_weight < 0.1, unretrievable but not deleted)
  that gets strongly activated rejoins the retrieval pool in the same turn.
- **Configurable thresholds** — defaults `SIMILARITY_MID=0.33` and `SIMILARITY_HIGH=0.56`,
  overridable by environment variables of the same name; `check_config()` enforces
  `0 < MID < HIGH ≤ 1`. `scripts/calibrate_thresholds.py` implements a P95/P25
  recalibration protocol.
- **Mild activation cap** — with `MILD_ONCE_PER_SESSION`, a memory is mildly activated at
  most once per session (strong activation is uncapped). Suppression happens before
  truncation, so it does not take a slot.

### Retrieval and context

- **Topic splitting** — before dehydrating, an LLM splits the session by topic and each
  segment is dehydrated separately, giving purer embeddings. If index validation or the LLM
  fails, the whole session falls back to one segment; one failed segment never affects the
  others (zero memory loss).
- **Two-channel retrieval** — `(0.7·vector + 0.3·keyword) × decay_weight`; the keyword
  channel catches names and proper nouns. The vector channel is a single normalized matrix
  multiply (activation and retrieval share the same similarities). The keyword channel uses
  SQLite's built-in FTS5 index with the `trigram` tokenizer (works for Chinese), with bm25
  min-max normalized to [0, 1] within the candidate set. If FTS5 is unavailable or the query
  is under 3 characters it falls back to rapidfuzz, then to vector-only.
- **Token budget** — `MAX_CONTEXT_TOKENS=1500` instead of a character-count heuristic. A
  conservative estimator (errs high) truncates per memory, always keeps procedural memories,
  and dropped memories are not counted as accessed.

### Keeping growth in check

- **Cold archiving** gives an append-only store a way out. Episodic memories that have sunk
  to the floor, were never retrieved (`access_count == 0`) and have been idle longer than
  `ARCHIVE_IDLE_DAYS` move to `memories_archive`. **Archiving is not deleting**: data and
  vectors stay, `/archive <keyword>` finds them, and revival still works. A memory that was
  actually used is never archived.
- **Consolidation** — `/consolidate` merges same-type pairs with similarity > 0.92 into one
  memory via the LLM; the old memory's `superseded_by` points to the new one. `preview` mode
  costs nothing.

## Integration

### Python API

Besides the bundled CLI, EngramTide provides a local Python API. Run from the repo root, or
add the repo root to your Python environment:

```python
from engramtide import EngramTide


async def run_conversation(agent, user_inputs: list[str]) -> list[str]:
    engine = EngramTide(db_path="data/memories.db")
    session = engine.start_session()
    responses = []

    for user_input in user_inputs:
        prepared = await session.prepare_turn(user_input)

        # Four groups of memory snippets; format them for your agent's prompt.
        sections = prepared.prompt_sections()
        response = await agent.generate(
            user_input=user_input,
            memory_context=sections,
        )

        # Only memories actually handed to the agent count as accessed;
        # retrying the same turn does not double-count.
        session.acknowledge_used(prepared.turn_id)
        session.add_message("assistant", response)
        responses.append(response)

    # Extract and write new memories once the conversation is over.
    await session.end()
    engine.close()
    return responses
```

| API | Purpose |
| --- | --- |
| `EngramTide.start_session()` | Run decay and collect surfacing candidates for the session |
| `session.prepare_turn()` | Activate, retrieve, and build four-group memory context within the token budget |
| `session.acknowledge_used()` | Count access for memories the host actually used; idempotent on retry |
| `session.add_message()` | Record the host agent's reply for extraction at session end |
| `session.end()` | Topic split, dehydrate, and run the type-aware write pipeline |
| `list_memories()` / `get_memory()` | Inspect current memories |
| `export_memories()` | Export JSON-compatible data without embeddings |
| `delete_memories()` | Hard-delete memories and their access/decay logs |
| `remember()` | Explicitly write one memory through the type-aware pipeline |
| `search_memories()` | Read-only search: no activation, no access count, no weight change |

The Python API currently assumes one process and one SQLite database; don't create several
`EngramTide` instances pointing at different databases in the same process.
`prepare_turn()` records the user message; after the host replies, call
`add_message("assistant", response)`. If the host ends up using only some memories, pass
just those IDs to `acknowledge_used(turn_id, memory_ids=[...])`.

### Claude Code: hook injection + MCP writes

EngramTide runs as a single service with two interfaces sharing one SQLite connection, one
vector cache and one session state:

| Interface | Endpoint | Role |
| --- | --- | --- |
| HTTP hook | `/hooks/claude-code/*` | **Read**: inject memories every turn; record the raw conversation |
| MCP | `/mcp` | **Write**: dehydrate, remember, consolidate, forget, resolve conflicts; plus read-only queries and stats |

Injection does not depend on the model choosing to call a tool. Every prompt triggers Claude
Code's `UserPromptSubmit` hook; the server activates, retrieves and trims, then returns the
memories as `additionalContext`. Hooks never write memories — writes only happen through
explicit MCP calls.

**1. Start the service**

```powershell
python -m engramtide.mcp
```

**2. Register MCP (write tools)**

```bash
claude mcp add --transport http engramtide http://127.0.0.1:8765/mcp
```

**3. Configure hooks** (`~/.claude/settings.json`)

```json
{
  "hooks": {
    "UserPromptSubmit": [
      { "hooks": [ { "type": "http", "url": "http://127.0.0.1:8765/hooks/claude-code/user-prompt-submit", "timeout": 10 } ] }
    ],
    "Stop": [
      { "hooks": [ { "type": "http", "url": "http://127.0.0.1:8765/hooks/claude-code/stop", "timeout": 5 } ] }
    ],
    "PostCompact": [
      { "hooks": [ { "type": "http", "url": "http://127.0.0.1:8765/hooks/claude-code/post-compact", "timeout": 5 } ] }
    ]
  }
}
```

Each hook does one thing:

| Hook | What it does |
| --- | --- |
| `UserPromptSubmit` | Records user input; lazily creates the session on the first prompt (decay + maintenance + surfacing); activates, retrieves and injects. Injected memories count as accessed |
| `Stop` | Records the assistant's final reply for later dehydration |
| `PostCompact` | After context compaction, allows previously injected memories to be injected again |

Memories already injected in a session are not injected again (they're still in context).
Slash commands and very short inputs are recorded but not injected. If the service fails,
hooks return an empty response — **they never block or interrupt the user's input**.

Older Claude Code versions without `type: "http"` can use a command hook; the script needs
only the standard library:

```json
{ "type": "command", "command": "python /path/to/EngramTide/scripts/claude_hook.py user-prompt-submit" }
```

Same for `stop` and `post-compact`.

**4. Writing memories**

| Tool | Purpose |
| --- | --- |
| `dehydrate` | Topic-split, dehydrate and write the not-yet-processed part of the conversation. Safe to call repeatedly — only new turns are processed; `scope="pending"` sweeps all sessions; `dry_run` previews |
| `remember` | Write one memory explicitly; replace/reinforce/dedupe/conflict rules still apply |
| `consolidate` | Merge near-duplicate memories; preview by default |
| `list_conflicts` / `resolve_conflict` / `undo_supersede` | Review pending conflicts, keep new / old / both, or reverse a supersede |
| `forget` | Irreversible hard delete; get the user's explicit confirmation first |
| `restore_archived` / `run_maintenance` | Restore an archived memory / run maintenance now |
| `search_memories` | Explicit query, **read-only**: no activation, no access count |
| `list_memories` / `export_memories` / `memory_stats` / `search_archive` | Browse, export, stats (including sessions awaiting dehydration), search the archive |

Dehydration only happens when `dehydrate` is called. The injected block
`<engramtide-memory session="…">` carries the current session ID for the model to use.
Conversation text that hasn't been dehydrated stays in the database and can be processed
later with `dehydrate(scope="pending")`.

<details>
<summary>Environment variables and network security</summary>

| Variable | Default | Description |
| --- | --- | --- |
| `ENGRAMTIDE_MCP_HOST` | `127.0.0.1` | Bind address; use `0.0.0.0` only on a trusted LAN |
| `ENGRAMTIDE_MCP_PORT` | `8765` | Port |
| `ENGRAMTIDE_MCP_PATH` | `/mcp` | Streamable HTTP endpoint path |
| `ENGRAMTIDE_MCP_ALLOWED_HOSTS` | local Host | Required when not bound to loopback; comma-separated |
| `ENGRAMTIDE_MCP_ALLOWED_ORIGINS` | local Origin | Set for browser clients making cross-origin requests |
| `ENGRAMTIDE_DB_PATH` | inherits `MEMORY_DB_PATH` | SQLite file used by the service |
| `ENGRAMTIDE_SESSION_TTL_SECONDS` | `86400` | Idle session expiry |
| `ENGRAMTIDE_MAX_SESSIONS` | `32` | Max sessions kept; least recently used are evicted |
| `ENGRAMTIDE_HOOK_TOKEN` | empty | If set, hook requests must send `Authorization: Bearer <token>` (pass it via `headers` + `allowedEnvVars` in settings) |
| `HOOK_ENABLED` | `true` | When off, only record conversation text, no injection |
| `HOOK_DEDUP_INJECTED` | `true` | When off, inject in full every turn |
| `HOOK_MIN_PROMPT_CHARS` | `4` | Shorter inputs are not injected |
| `HOOK_MAX_CONTEXT_CHARS` | `9000` | Injection size cap (Claude Code's limit is 10000) |
| `HOOK_EMBED_TIMEOUT_SECONDS` | `4` | Skip injection this turn on timeout; must be below the hook `timeout` |
| `HOOK_BUFFER_RETENTION_DAYS` | `7` | Retention for dehydrated conversation text; undehydrated text is never auto-deleted |

The MCP endpoint has no OAuth or token auth. It binds to loopback by default; only listen on
`0.0.0.0` when every device on the network is trusted and firewalled. In that case, put the
real server address (with port) in `ENGRAMTIDE_MCP_ALLOWED_HOSTS`, and configure Origin for
browser clients. Both MCP and hook endpoints use the official SDK's Host/Origin validation.
Session state lives in the process and is rebuilt on the next prompt after a restart;
long-term memories and conversation text live in SQLite and are unaffected. **Do not expose
this port to the public internet.**

Conversation text (the `conversation_turns` table) is the input to dehydration and contains
the user's full conversations. `memory_stats` shows its row count; it is cleaned up after
dehydration according to the retention period.

</details>

## CLI commands

| Command | Description |
| --- | --- |
| `/exit` `/quit` | End the session: topic split + dehydrate + write, then exit |
| `/memories` | Print the 10 most recent memories |
| `/consolidate` | Merge near-duplicates (LLM fusion + supersede) |
| `/consolidate preview` | Preview merge candidates (free, no changes) |
| `/conflicts` | List pending conflicts between new and old memories |
| `/conflicts resolve <n> <new\|old\|both>` | Resolve a conflict: keep new, old, or both |
| `/debug on` / `off` | Toggle debug logging |
| `/debug decay` `surface` `activation` `retrieval` `context` `conflicts` | See [above](#inspect-everything-switch-off-anything) |
| `/stats` | Memory count, type distribution, 30-day net growth, DB size |
| `/maintenance` | Run cold archiving + supersede cleanup + log retention now |
| `/archive <keyword>` | Search archived memories (archiving is not deleting) |

## Why it works this way

EngramTide doesn't try to replicate the brain. It takes findings from cognitive science that
can become software mechanisms. Four of them directly shaped the implementation:

- **Memory needs a time dimension.** Ebbinghaus's (1885) quantitative work on retention and
  forgetting is why episodic and emotional memories decay over time instead of keeping a
  fixed weight.
- **Context can bring memories back.** Collins & Loftus's (1975)
  [spreading activation theory](https://doi.org/10.1037/0033-295X.82.6.407) becomes
  context-aware activation in embedding space.
- **Not retrieved is not gone.** Bjork & Bjork (1992) distinguish storage strength from
  retrieval strength — the direct source of "sunk memories are kept, not deleted, and can
  return in the right context".
- **Used memories last longer.** Roediger & Karpicke's (2006)
  [testing effect](https://doi.org/10.1111/j.1467-9280.2006.01693.x) is the
  `1 + ln(1 + access_count)` term in the decay formula.

On top of that, the memory stream of Park et al. (2023),
[Generative Agents](https://doi.org/10.1145/3586183.3606763) — EngramTide further separates
"generating a new reflection" from "resurfacing an existing memory", so important
experiences can enter the current context on their own.

> In one line: memory is not static data. It is a living state that fades, changes with
> use, and can be woken by the present moment.

## Appendix

### Decay and activation formulas

| Type | Decay rate | Notes |
|------|--------|------|
| semantic | 0 | Never decays |
| procedural | 0 | Never decays |
| episodic | `0.05` | Standard Ebbinghaus |
| emotional | `0.05 × (1 - arousal × 0.7)` | Higher arousal, slower decay |

```text
multiplier = exp(-rate × hours_elapsed / (24 × (1 + ln(1 + access_count))))
new_weight = max(0.01, old_weight × multiplier)
```

Per-turn activation (decay is the multiplicative channel, activation the additive one):

```text
sim > SIMILARITY_HIGH                    → weight = min(1.0, weight + 0.2), access_count + 1
SIMILARITY_MID < sim ≤ SIMILARITY_HIGH   → weight = min(1.0, weight + 0.05), at most once per memory per session
At most 30 activations per turn (highest similarity first)
```

### Surfacing rules

| Priority | Condition | Threshold |
|--------|------|------|
| R1 | procedural | Always surfaces |
| R2 | emotional | `arousal > 0.7` and `decay_weight > 0.3` |
| R3 | unresolved | `decay_weight > 0.2` |
| R4 | recent episodic | `≤ 3 days` and `decay_weight > 0.5` |

Beyond the cap (8), R1 > R2 > R3 > R4; within a rule, by decay_weight descending.

### Project layout

```text
EngramTide/
├── config.py              # All thresholds, feature flags and service config
├── main.py                # CLI loop (decay → surface → activate → retrieve → context → write)
├── engramtide/
│   ├── api.py             # EngramTide / EngramTideSession facade
│   ├── service.py         # MemoryService: hook read path + MCP write path
│   ├── hooks/             # Claude Code HTTP hook routes (UserPromptSubmit / Stop / PostCompact)
│   └── mcp/               # Streamable HTTP server: MCP tools + mounted hook routes
├── core/
│   ├── memory_store.py    # SQLite storage (CRUD + meta + FTS5 + archive + conflict tables)
│   ├── vector_index.py    # In-process normalized vector matrix cache (one matmul for all similarities)
│   ├── conflict.py        # Conflict candidate recall + batched relation judgment
│   ├── maintenance.py     # Cold archiving / supersede cleanup / log retention
│   ├── embedding.py       # Embedding API client
│   ├── dehydrator.py      # Topic splitting + per-segment dehydration
│   ├── retriever.py       # Vector + keyword two-channel retrieval
│   ├── context_builder.py # Constitutional-AI-style context + token budget
│   ├── llm.py             # LLM backend: OpenAI-compatible HTTP or local claude CLI
│   ├── chat.py            # Chat replies for the CLI
│   ├── decay.py           # Decay engine + surfacing + per-turn activation
│   ├── memory_writer.py   # Type-aware write pipeline
│   └── consolidator.py    # Consolidation, dedup and daily fragment merge
├── prompts/               # Interaction constitution / hook template / dehydration / topic split / fusion
├── utils/                 # Cosine similarity, UTC time helpers, conservative token estimator
├── scripts/
│   ├── rebuild_embeddings.py    # Rebuild all embeddings after changing model or dimension
│   ├── calibrate_thresholds.py  # SIMILARITY_MID / HIGH recalibration (P95/P25 protocol)
│   ├── import_diary.py          # Import Markdown diaries as memories
│   └── claude_hook.py           # Command-hook fallback for older Claude Code (stdlib only)
├── tests/                 # Unit + integration tests (577)
└── data/                  # SQLite database directory
```

### Tech stack

- **Language:** Python 3.10+
- **Database:** SQLite (WAL mode)
- **Vector storage:** numpy float32 BLOBs in SQLite (L2-normalized on write, 512 dims by default)
- **Vector search:** brute-force normalized matrix multiply. **Deliberately no faiss / HNSW** —
  under ~20k active memories, a matmul is faster than ANN and needs no extra index memory,
  persistence or add/delete sync. Past `ANN_BACKEND_THRESHOLD` it suggests switching to
  `sqlite-vec`
- **LLM:** any OpenAI-compatible endpoint (DeepSeek by default), or the local `claude` CLI
- **Embedding:** separate OpenAI-compatible `/v1/embeddings` provider
- **Keyword index:** SQLite built-in FTS5 (`trigram` tokenizer, no new dependency); rapidfuzz as fallback
- **Agent protocol:** Claude Code HTTP hooks (injection) + MCP Streamable HTTP (writes, official Python SDK)

### Running tests

```powershell
pytest -p asyncio -o asyncio_mode=auto
```

**577 tests** cover decay math, activation threshold boundaries, surfacing, the write
pipeline, conflict recall and judgment with rule fallback, topic-split fallback,
two-channel scoring, token-budget truncation, session caps, consolidation end to end, the
Python API, hook injection (dedup / replay / fail-open / security checks) and field-level
equivalence with the Python API path, incremental and idempotent dehydration, the claude CLI
backend, the MCP tool contract, feature-flag fallback equivalence, and core regressions.
Some are strict millisecond-level performance benchmarks whose results depend on machine
load and hardware.

## License

[MIT License](LICENSE).

---

<div align="center">

If EngramTide helps you, issues, pull requests and stars are all welcome.

</div>
