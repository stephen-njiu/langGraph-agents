# LangChain Graph — Frontend (Next.js)

This is the modern, streaming chat UI for the LangChain Graph platform, built with Next.js 14+, React, Zustand, shadcn/ui, and Tailwind CSS.

---

## Features

- **Streaming AI chat** with real-time token updates
- **Persistent threads** (local and server-side)
- **Ephemeral reasoning**: see agent "thoughts" and tool use
- **Modern UI/UX**: full-width chat, auto-expanding input, responsive sidebar, dark mode
- **Accessible controls**: keyboard navigation, ARIA labels

---

## Getting Started

```bash
npm install
npm run dev
```

Visit [http://localhost:3000](http://localhost:3000) to use the chat UI.

---

## Project Structure

- `app/` — Main pages and chat logic
- `components/ui/` — UI primitives (button, textarea, etc.)
- `lib/` — Utility functions

---

## Configuration

- Edit `app/page.tsx` for main chat logic
- Customize UI in `components/ui/` and `app/ChatMessage.tsx`

---

## License

MIT
