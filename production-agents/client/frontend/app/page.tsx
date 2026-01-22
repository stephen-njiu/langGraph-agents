"use client";

import { useEffect, useRef, useState } from "react";
import { nanoid } from "nanoid";
import { Menu, Trash2, Plus } from "lucide-react";
import clsx from "clsx";
import { ChatInput } from "./ChatInput";

import { create } from "zustand";
import { persist } from "zustand/middleware";
import MarkdownRenderer from "./MarkdownRenderer";
/* ---------------------------------------------
   Types
--------------------------------------------- */
type Role = "user" | "assistant";

interface Message {
  id: string;
  role: Role;
  content: string;
}

interface Thread {
  threadId: string;
  messages: Message[];
  createdAt: number;
}


interface ChatState {
  userId: string;
  threads: Record<string, Thread>;
  activeThreadId: string | null;
  initUser: () => void;
  newChat: () => void;
  setActiveThread: (id: string) => void;
  deleteThread: (id: string) => void;
  addMessage: (threadId: string, msg: Message) => void;
  appendAssistantChunk: (threadId: string, chunk: string) => void;
}

export const useChatStore = create<ChatState>()(
  persist(
    (set, get) => ({
      userId: "",
      threads: {},
      activeThreadId: null,
      initUser: () => {
        if (!get().userId) {
          set({ userId: nanoid() });
        }
        if (!get().activeThreadId) {
          get().newChat();
        }
      },
      newChat: () => {
        const id = nanoid();
        set((state) => ({
          activeThreadId: id,
          threads: {
            ...state.threads,
            [id]: {
              threadId: id,
              messages: [],
              createdAt: Date.now(),
            },
          },
        }));
      },
      setActiveThread: (id: string) => set({ activeThreadId: id }),
      deleteThread: (id: string) =>
        set((state) => {
          const copy = { ...state.threads };
          delete copy[id];
          return {
            threads: copy,
            activeThreadId:
              state.activeThreadId === id ? null : state.activeThreadId,
          };
        }),
      addMessage: (threadId: string, msg: Message) =>
        set((state) => ({
          threads: {
            ...state.threads,
            [threadId]: {
              ...state.threads[threadId],
              messages: [...state.threads[threadId].messages, msg],
            },
          },
        })),
      appendAssistantChunk: (threadId: string, chunk: string) =>
        set((state) => {
          const msgs = state.threads[threadId].messages;
          const last = msgs[msgs.length - 1];
          if (last?.role === "assistant") {
            last.content += chunk;
            return { threads: { ...state.threads } };
          }
          return {
            threads: {
              ...state.threads,
              [threadId]: {
                ...state.threads[threadId],
                messages: [
                  ...msgs,
                  { id: nanoid(), role: "assistant", content: chunk },
                ],
              },
            },
          };
        }),
    }),
    { name: "chatgpt-like-store" }
  )
);

/* ---------------------------------------------
   Page
--------------------------------------------- */
export default function Page() {
  const {
    userId,
    threads,
    activeThreadId,
    initUser,
    newChat,
    setActiveThread,
    deleteThread,
    addMessage,
    appendAssistantChunk,
  } = useChatStore();

  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  // Ephemeral streaming UI state (not persisted)
  const [reasoning, setReasoning] = useState("");
  const reasoningStartRef = useRef<number | null>(null);
  const reasoningEndTimeoutRef = useRef<number | null>(null);
  const [thoughtLabel, setThoughtLabel] = useState<{threadId: string, label: string} | null>(null);
  const thinkingClearTimeoutRef = useRef<number | null>(null);
  const [customEvents, setCustomEvents] = useState([] as { type: string; data: string }[]);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const bottomRef = useRef<HTMLDivElement>(null);

  const activeThread = activeThreadId
    ? threads[activeThreadId]
    : null;

  useEffect(() => {
    initUser();
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [activeThread?.messages.length]);

  // Render helper: limit reasoning preview to two lines of text
  const renderTwoLinePreview = (text: string) => {
    const lines = text.split(/\r?\n/).filter(Boolean);
    const take = lines.slice(0, 2).join(" ");
    if (take.length > 400) return take.slice(0, 400) + "...";
    return take;
  };

  /* ---------------------------------------------
     Send Message (Streaming)
  --------------------------------------------- */
  const clearReasoningEndTimer = () => {
    if (reasoningEndTimeoutRef.current) {
      clearTimeout(reasoningEndTimeoutRef.current);
      reasoningEndTimeoutRef.current = null;
    }
  };

  const formatDuration = (ms: number) => {
    const s = Math.floor(ms / 1000);
    if (s < 60) return `${s}s`;
    const m = Math.floor(s / 60);
    const rem = s % 60;
    return `${m}m ${rem}s`;
  };

  const scheduleReasoningEnd = () => {
    clearReasoningEndTimer();
    reasoningEndTimeoutRef.current = window.setTimeout(() => {
      if (reasoningStartRef.current && thoughtLabel) {
        const dur = Date.now() - reasoningStartRef.current;
  setThoughtLabel({threadId: activeThreadId ?? "", label: `thought for ${formatDuration(dur)}`});
        if (thinkingClearTimeoutRef.current) {
          clearTimeout(thinkingClearTimeoutRef.current);
        }
      }
      setTimeout(() => {
        setReasoning("");
        setCustomEvents([]);
      }, 1000);
      reasoningStartRef.current = null;
    }, 900);
  };

  const sendMessage = async () => {
    if (!input.trim() || !activeThreadId) return;

    const userMsg: Message = {
      id: nanoid(),
      role: "user",
      content: input,
    };

    addMessage(activeThreadId, userMsg);
    setInput("");
    setLoading(true);

    const res = await fetch(process.env.NEXT_PUBLIC_API_URL!, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        user_id: userId,
        thread_id: activeThreadId,
        message: userMsg.content,
      }),
    });

    const reader = res.body?.getReader();
    const decoder = new TextDecoder();

    if (!reader) {
      setLoading(false);
      return;
    }

    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        const chunk = decoder.decode(value, { stream: true });

        chunk
          .split("\n")
          .filter(Boolean)
          .forEach((line) => {
            try {
              const json = JSON.parse(line);

              switch (json.type) {
                case "reasoning":
                  if (!reasoningStartRef.current) {
                    reasoningStartRef.current = Date.now();
                    if (thinkingClearTimeoutRef.current) {
                      clearTimeout(thinkingClearTimeoutRef.current);
                      thinkingClearTimeoutRef.current = null;
                    }
                  }
                  setReasoning((r) => r + json.data);
                  scheduleReasoningEnd();
                  break;

                case "tool_query":
                case "url":
                  setCustomEvents((prev) => [...prev, { type: json.type, data: json.data || json.query || json.data }]);
                  break;

                case "final_answer":
                  appendAssistantChunk(activeThreadId, json.data);
                  clearReasoningEndTimer();
                  if (reasoningStartRef.current) {
                    const dur = Date.now() - reasoningStartRef.current;
                    if (thinkingClearTimeoutRef.current) {
                      clearTimeout(thinkingClearTimeoutRef.current);
                    }
                    reasoningStartRef.current = null;
                    setTimeout(() => {
                      setReasoning("");
                      setCustomEvents([]);
                    }, 800);
                  }
                  break;

                case "summary":
                      setThoughtLabel({threadId: activeThreadId, label: `thought for ${formatDuration(Date.now() - (reasoningStartRef.current ?? Date.now()))}`});
                  setTimeout(() => { setReasoning(""); setCustomEvents([]); }, 500);
                  break;

                default:
                  break;
              }
            } catch (e) {
              // ignore parse errors
            }
          });
      }
    } finally {
      setLoading(false);
      if (reasoningEndTimeoutRef.current) { clearTimeout(reasoningEndTimeoutRef.current); reasoningEndTimeoutRef.current = null; }
      if (thinkingClearTimeoutRef.current) { clearTimeout(thinkingClearTimeoutRef.current); thinkingClearTimeoutRef.current = null; }
    }
  };

  /* ---------------------------------------------
     UI
  --------------------------------------------- */
  return (
    <div className="flex h-screen bg-zinc-900 text-zinc-100">
      {/* Sidebar */}
      <aside
        className={clsx(
          "fixed z-40 inset-y-0 left-0 w-64 bg-zinc-950 border-r border-zinc-800 p-4 transition-transform",
          sidebarOpen ? "translate-x-0" : "-translate-x-full"
        )}
        aria-label="Sidebar"
        tabIndex={sidebarOpen ? 0 : -1}
        role="dialog"
        aria-modal="true"
      >
        <div className="flex items-center gap-2 mb-4">
          <button
            className="flex-1 flex items-center gap-2 rounded bg-zinc-800 px-3 py-2"
            onClick={newChat}
          >
            <Plus size={16} /> New Chat
          </button>
          <button
            className="rounded bg-zinc-700 px-2 py-2 text-zinc-100"
            onClick={() => setSidebarOpen(false)}
            aria-label="Close sidebar"
          >
            ✕
          </button>
        </div>
        <div className="space-y-2">
          {Object.values(threads)
            .sort((a: any, b: any) => (b.createdAt ?? 0) - (a.createdAt ?? 0))
            .map((t) => (
              <div
                key={t.threadId}
                className={clsx(
                  "group flex items-center justify-between rounded px-2 py-2 cursor-pointer hover:bg-zinc-800",
                  activeThreadId === t.threadId && "bg-zinc-800"
                )}
                onClick={() => setActiveThread(t.threadId)}
              >
                <span className="truncate text-sm">
                  {t.messages?.[0]?.content || "New chat"}
                </span>
                <button
                  className="ml-2 p-2 rounded hover:bg-red-700 focus:bg-red-800 text-white"
                  aria-label="Delete chat"
                  onClick={(e) => {
                    e.stopPropagation();
                    if (window.confirm("Are you sure you want to delete this chat?")) {
                      deleteThread(t.threadId);
                    }
                  }}
                >
                  <Trash2 size={18} />
                </button>
              </div>
            ))}
        </div>
      </aside>

      {/* Main */}
      <main className="flex flex-1 flex-col">
        {/* Header */}
        <header className="flex items-center gap-3 border-b border-zinc-800 p-3">
          <button
            className="rounded bg-zinc-700 px-2 py-2 text-zinc-100"
            onClick={() => setSidebarOpen((v) => !v)}
            aria-label="Toggle sidebar"
          >
            <Menu />
          </button>
          <span className="font-semibold">Chat</span>
        </header>

        {/* Messages */}
  <div className="flex-1 overflow-y-auto px-2 md:px-0 py-4 flex flex-col items-center">
          {/* Ephemeral reasoning / custom events (top of chat) */}
          {(reasoning || customEvents.length > 0) && (
            <div className="w-full max-w-4xl mx-auto px-6 py-3 rounded-xl bg-linear-to-br from-zinc-800 to-zinc-900 border border-zinc-700 shadow-lg mb-3">
              <div className="text-sm text-zinc-300 font-medium mb-1">Reasoning</div>
              <div className="text-sm text-zinc-100 mb-2">
                {reasoning ? (
                  <span>
                    {renderTwoLinePreview(reasoning)}
                  </span>
                ) : (
                  <span className="text-zinc-400">Processing...</span>
                )}
              </div>
              {customEvents.length > 0 && (
                <div className="mt-2 text-xs text-zinc-400">
                  {customEvents.map((e, i) => (
                    <div key={i} className="mb-1">
                      <strong className="mr-2">{e.type}</strong>
                      <span className="text-zinc-200">{e.data}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
          {(activeThread?.messages as any[] | undefined)?.map((m: any) => (
            <div
              key={m.id}
              className="w-full max-w-4xl mx-auto mb-3"
            >
              <div className={clsx(
                "w-full rounded-2xl px-6 py-4 shadow-md",
                m.role === "user"
                  ? "bg-zinc-800 ml-auto max-w-[80%]"
                  : "bg-transparent mr-auto w-full"
              )}>
                <MarkdownRenderer content={m.content} />
              </div>
            </div>
          ))}

          {/* {activeThread?.messages.map((msg) => (
          <div
            key={msg.id}
            className={clsx(
              "p-4 rounded-lg mb-4",
              msg.role === "user" ? "bg-zinc-800 ml-auto max-w-[80%]" : "bg-transparent mr-auto w-full"
            )}
          >
            <div className="font-bold text-xs mb-1 uppercase opacity-50">
              {msg.role}
            </div>
            
            {msg.role === "assistant" ? (
              <MarkdownRenderer content={msg.content} />
            ) : (
              <div className="whitespace-pre-wrap">{msg.content}</div>
            )}
          </div>
        ))} */}
          {loading && (
            <div className="w-full max-w-2xl mx-auto text-center text-sm text-zinc-400">Processing...</div>
          )}
          <div ref={bottomRef} />
        </div>

        {/* Input */}
        <footer className="border-t border-zinc-800 px-2 md:px-0 py-4 flex justify-center">
          <div className="w-full max-w-4xl">
            <ChatInput
              value={input}
              onChange={setInput}
              onSend={sendMessage}
              loading={loading}
            />
          </div>
        </footer>
      </main>
    </div>
  );
}
