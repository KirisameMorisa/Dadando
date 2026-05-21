# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Dadando is a Call of Cthulhu (CoC 7e) AI assistant bot for QQ groups, built on SealDice + NapCat + Cerebras LLM.

**Data flow**: QQ user → NapCat.Shell (QQ bot) → SealDice Core (dice engine) → sealdice-ai.js (plugin) → FastAPI (app.py :8000) → Cerebras LLM → response

## Running the System

```bash
# 1. Start FastAPI backend (port 8000)
cd SealDice-AI
python -m uvicorn app:app --host 0.0.0.0 --port 8000

# 2. Start SealDice core
SealDice/sealdice-core_1.5.1_windows_amd64/sealdice-core.exe

# 3. Start NapCat QQ bot
NapCat.Shell/launcher-user.bat
```

Health check: `GET http://127.0.0.1:8000/health`

## Python Dependencies

No requirements.txt exists. Required packages: `fastapi`, `uvicorn`, `openai`, `pydantic`

## Architecture

### SealDice-AI/app.py (~1090 lines)

The FastAPI backend. Structured in numbered sections (一 through 十一):

- **Chat modes**: `ask` (universal Q&A, LLM router auto-detects rule queries), `askrule` (force rule lookup), `npc`, `scene`, `sum`
- **LLM router**: Classifies user queries as `rule` / `general` / `irrelevant` and extracts lookup keywords. Uses term hints (~333 terms injected into router prompt) to help the LLM pick canonical terms.
- **4-layer keyword lookup**: Exact match (100) → substring match (40/30) → fuzzy edit-distance match (18-30) → body-text search (10). Keywords from the router are looked up in a pre-built index of ~3275 reference entries.
- **Long reply splitting**: `split_reply()` splits long answers into multiple segments for natural QQ group delivery. `/chat` returns `{"ok": true, "reply": ["段落1", "段落2", ...]}`.
- **LRU-cached data loading**: `load_reference_sources()`, `build_reference_entries()`, `build_reference_entry_map()`, `build_global_reference_key_map()` — all cached with `@lru_cache(maxsize=1)`. Restart the server to reload reference data.

### SealDice/ai-plugin/sealdice-ai.js (~510 lines)

SealDice UserScript plugin. Registers commands, manages permissions/cooldowns, and bridges to the FastAPI backend via `POST /chat`.

**Three identical copies must be kept in sync**:
1. `SealDice-AI/sealdice-ai.js` — source copy
2. `SealDice/ai-plugin/sealdice-ai.js` — plugin directory
3. `SealDice/sealdice-core_1.5.1_windows_amd64/data/default/scripts/sealdice-ai.js` — runtime (loaded by SealDice core)

After editing, copy to all three locations.

### SealDice-AI/coc_reference_library/

Seven JSON reference files (rules, skills, glossary, occupations, monsters, magic, tomes). Each has `helpdoc` dict mapping entry names to content text. Entries can be aliases (value = `"{target_entry}"`). Total ~3MB.

## Key Configuration

| Setting | Location | Value |
|---------|----------|-------|
| API base URL | app.py / env `API_BASE_URL` | `https://api.cerebras.ai/v1` |
| Model name | app.py / env `MODEL_NAME` | `qwen-3-235b-a22b-instruct-2507` |
| FastAPI URL | sealdice-ai.js CONFIG | `http://127.0.0.1:8000/chat` |
| Allowed QQ groups | sealdice-ai.js CONFIG | `QQ-Group:<your-group-id>` |
| Master users | sealdice-ai.js CONFIG | `QQ:<your-qq-number>` |

## Language and Style

- All prompts, user-facing text, and comments are in **Chinese**
- app.py comments use Chinese; code identifiers use English
- sealdice-ai.js comments use Chinese; code identifiers use English
- Bot output must sound like a casual Chinese KP chatting in QQ — short sentences, no essay-style writing
