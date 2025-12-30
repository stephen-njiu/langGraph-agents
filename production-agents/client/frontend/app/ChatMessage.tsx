"use client";
import { ReactNode } from "react";
import { cn } from "@/components/ui/utils";
interface ChatMessageProps {
  role: "user" | "assistant";
  children: ReactNode;
  thought?: string;
}

export function ChatMessage({ role, children, thought }: ChatMessageProps) {
  return (
    <div className={cn(
      "w-full px-0 py-2",
      role === "user" ? "" : ""
    )}>
      <div className={cn(
        "w-full bg-zinc-800 text-zinc-100 rounded-lg p-4 mb-1 border border-zinc-700",
        role === "user" ? "bg-blue-600 text-white" : "bg-zinc-800 text-zinc-100"
      )}>
        {children}
      </div>
      {thought && (
        <div className="text-xs text-zinc-400 mt-1 mb-2 w-full">{thought}</div>
      )}
    </div>
  );
}
