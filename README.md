# Dadando — CoC 7e AI Game Master Assistant

A Call of Cthulhu 7e AI assistant bot for QQ groups. Routes user queries
through an LLM classifier, looks up rules / skills / monsters / occupations /
magic / tomes / glossary entries from a structured reference index, and
delivers grounded answers back into the group.

```
QQ user → NapCat (QQ bot) → SealDice (dice engine) → sealdice-ai.js plugin
       → FastAPI backend (this repo) → Cerebras LLM (Qwen-3-235B) → reply
```

## What's in this repository

This repo contains the parts of the system that are mine to publish:

```
SealDice-AI/
  app.py                       # FastAPI backend (~1090 lines)
  sealdice-ai.js               # SealDice plugin (~510 lines)
  coc_reference_library/       # 7 reference JSON files (~3 MB)
CLAUDE.md                      # Agent / contributor guidelines
LICENSE                        # MIT
```

Third-party runtimes — **NapCat.Shell** (QQ bot launcher) and **SealDice
core** (dice engine) — are intentionally *not* included. Download them from
their upstream projects:

- NapCat: https://github.com/NapNeko/NapCatQQ
- SealDice: https://github.com/sealdice/sealdice-core

## Quick start

### 1. Backend (FastAPI)

```bash
cd SealDice-AI

# Install dependencies
pip install fastapi uvicorn openai pydantic

# Provide your LLM API key (Cerebras-compatible / OpenAI-compatible)
export API_KEY=your_api_key_here
# Optional overrides:
# export API_BASE_URL=https://api.cerebras.ai/v1
# export MODEL_NAME=qwen-3-235b-a22b-instruct-2507

# Start the server
python -m uvicorn app:app --host 0.0.0.0 --port 8000
```

Health check: `GET http://127.0.0.1:8000/health`

### 2. SealDice plugin

1. Install SealDice core and a QQ bridge (NapCat).
2. Copy `SealDice-AI/sealdice-ai.js` into SealDice's
   `data/default/scripts/` directory.
3. Open `sealdice-ai.js` and edit the `CONFIG` block:
   - `API_URL` → point to your running FastAPI instance
   - `ALLOWED_GROUPS` → add your QQ groups (`'QQ-Group:123456789'`)
   - `MASTER_USERS` → add your master QQ accounts (`'QQ:123456789'`)
4. Restart SealDice. The plugin will register the `.ai` family of commands.

## Architecture highlights

- **LLM router**: Classifies each user query as `rule` / `general` /
  `irrelevant` and emits canonical lookup keywords. Term hints
  (~333 terms) are injected into the router prompt to help the model pick
  canonical Chinese rule terminology.
- **4-layer keyword lookup**: Exact match (score 100) → substring match
  (40/30) → fuzzy edit-distance match (18–30) → body-text search (10).
  Matches against a pre-built index of ~3,275 reference entries.
- **Long-reply splitter**: `split_reply()` breaks long answers into
  multiple segments that match natural QQ chat cadence; the plugin posts
  them sequentially.
- **LRU-cached reference loaders**: All seven JSON files are loaded once
  and cached. Restart the server to reload reference data.

## Chat modes

| Mode | Purpose |
|------|---------|
| `ask` | Universal Q&A (router auto-detects rule queries) |
| `askrule` | Force a rule lookup |
| `npc` | Generate an NPC profile |
| `scene` | Generate a scene description |
| `sum` | Summarize a long block of text |

## Configuration reference

| Setting | Where | Default |
|---------|-------|---------|
| `API_BASE_URL` | env / `app.py` | `https://api.cerebras.ai/v1` |
| `API_KEY` | env (**required**) | — |
| `MODEL_NAME` | env / `app.py` | `qwen-3-235b-a22b-instruct-2507` |
| `REFERENCE_LIBRARY_DIR` | env / `app.py` | `./SealDice-AI/coc_reference_library` |
| `API_URL` (plugin) | `sealdice-ai.js` CONFIG | `http://127.0.0.1:8000/chat` |

## License

MIT — see [LICENSE](LICENSE).
