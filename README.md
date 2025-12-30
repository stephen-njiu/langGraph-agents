my_env2 = `PS C:\Generative_AI\lgp\Scripts\python.exe`

# LangChain Graph: Modern Streaming AI Chat Platform

This project is a full-stack, production-ready AI chat platform built with:

- **FastAPI** (Python) backend for streaming, persistence, and agent orchestration
- **Next.js** (React, TypeScript) frontend for a modern, responsive chat UI
- **Postgres** for persistent chat history and agent state
- **LangGraph** and **LangChain** for advanced agent reasoning, tools, and streaming

---

## Monorepo Structure

- `production-agents/server/` — FastAPI backend (streaming, tools, Postgres persistence)
- `production-agents/client/frontend/` — Next.js 14+ frontend (modern chat UI, Zustand, shadcn/ui, Tailwind)
- `agents/`, `reflection/`, `reflexion/`, `react/` — Experimental and research agents, chains, and state graphs
- `data/` — Datasets, exports, and reference data

---

## Features

- **Streaming Chat**: Real-time, token-by-token AI responses
- **Persistent Threads**: All chat history is stored in Postgres
- **Ephemeral Reasoning**: See agent "thoughts" and tool usage as they happen
- **Modern UI/UX**: Full-width chat, auto-expanding input, responsive sidebar, dark mode, accessible controls
- **Tool Use**: Integrated search, code execution, and more via LangChain tools
- **Self-Validation**: Agents can critique and improve their own answers

---

## Quickstart

### 1. Backend (FastAPI)

```bash
cd production-agents
pip install -r ../../requirements.txt
export DATABASE_URL=postgresql+asyncpg://user:pass@localhost:5432/yourdb
uvicorn main:app --reload
```

### 2. Frontend (Next.js)

```bash
cd production-agents/client/frontend
npm install
npm run dev
```

Visit [http://localhost:3000](http://localhost:3000) for the chat UI.

---

## Project Layout

- `production-agents/server/app.py` — Main FastAPI app (streaming, tools, validation)
- `production-agents/main.py` — API entrypoint for agent graph
- `production-agents/agent.py` — Agent logic, state, and tool integration
- `production-agents/client/frontend/app/` — Next.js pages and components

---

## Requirements

- Python 3.10+
- Node.js 18+
- Postgres 14+

---

## License

MIT

---

For more details, see the `README.md` in each subproject.
