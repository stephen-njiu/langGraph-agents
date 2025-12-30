# LangChain Graph — Server (FastAPI)

This is the FastAPI backend for the LangChain Graph platform. It provides:

- **Streaming AI chat API** (token-by-token responses)
- **Persistent chat history** in Postgres
- **Agent orchestration** with LangGraph and LangChain
- **Tool integration** (search, code execution, etc.)
- **Self-validation**: agents can critique and improve their own answers

---

## Features

- FastAPI with async endpoints
- Streaming JSON responses for chat
- Postgres persistence (async)
- Modular agent graph (LangGraph)
- Tool use and ephemeral reasoning

---

## Quickstart

```bash
cd production-agents
pip install -r ../../requirements.txt
export DATABASE_URL=postgresql+asyncpg://user:pass@localhost:5432/yourdb
uvicorn main:app --reload
```

---

## Key Files

- `app.py` — Main FastAPI app (streaming, tools, validation)
- `main.py` — API entrypoint for agent graph
- `agent.py` — Agent logic, state, and tool integration

---

## Requirements

- Python 3.10+
- Postgres 14+

---

## License

MIT
