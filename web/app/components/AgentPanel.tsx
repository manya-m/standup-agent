"use client";

import { useDataChannel } from "@livekit/components-react";
import { useCallback, useState } from "react";

// Mirrors standup_agent/events.py: one JSON object per message on topic "agent-events".
type AgentEvent = { type: string; ts: number; [k: string]: unknown };

const decoder = new TextDecoder();

const COLORS: Record<string, string> = {
  respond: "text-emerald-400",
  interrupt: "text-amber-400",
  backchannel: "text-sky-400",
  silent: "text-neutral-500",
};

function describe(e: AgentEvent): { label: string; detail: string; color?: string } {
  switch (e.type) {
    case "utterance":
      return { label: String(e.speaker), detail: String(e.text) };
    case "addressee": {
      const r = e.result as { target: string; confidence: number; reason: string; source: string };
      return {
        label: "addressee",
        detail: `${r.target} (${r.confidence.toFixed(2)}, ${r.source}, ${e.classify_ms} ms) · ${r.reason}`,
        color: r.target === "agent" ? "text-indigo-300" : "text-neutral-400",
      };
    }
    case "decision":
      return {
        label: "decision",
        detail: `${e.decision}${e.decide_ms !== undefined ? ` after ${e.decide_ms} ms` : ""}${
          e.reason ? ` (${e.reason})` : ""
        }`,
        color: COLORS[String(e.decision)],
      };
    case "latency":
      return { label: "latency", detail: `first audio ${e.first_audio_ms} ms after deciding` };
    case "barge_in":
      return { label: "barge-in", detail: `${e.by} talked over the agent`, color: "text-amber-400" };
    case "agent_state":
      return e.speaking
        ? { label: "agent", detail: "speaking…", color: "text-indigo-300" }
        : {
            label: "agent",
            detail: `said: “${e.said}”${e.interrupted ? " (cut off)" : ""}`,
            color: "text-indigo-300",
          };
    case "error":
      return { label: "error", detail: `${e.where}: ${e.error}`, color: "text-red-400" };
    default:
      return { label: e.type, detail: "" };
  }
}

export function AgentPanel() {
  const [events, setEvents] = useState<AgentEvent[]>([]);
  const onMessage = useCallback((msg: { payload: Uint8Array }) => {
    try {
      const e = JSON.parse(decoder.decode(msg.payload)) as AgentEvent;
      setEvents((prev) => [e, ...prev].slice(0, 200));
    } catch {
      /* ignore malformed payloads */
    }
  }, []);
  useDataChannel("agent-events", onMessage);

  return (
    <aside className="flex max-h-[85vh] flex-col rounded-lg border border-neutral-800 bg-neutral-950">
      <div className="border-b border-neutral-800 px-4 py-3">
        <h2 className="font-semibold">What the agent is thinking</h2>
        <p className="text-xs text-neutral-500">Live addressee, turn decisions and latency</p>
      </div>
      <ol className="flex-1 space-y-2 overflow-y-auto p-4 font-mono text-xs">
        {events.length === 0 && <li className="text-neutral-500">Waiting for the agent…</li>}
        {events.map((e, i) => {
          const d = describe(e);
          return (
            <li key={`${e.ts}-${i}`} className="leading-relaxed">
              <span className="text-neutral-600">
                {new Date(e.ts * 1000).toLocaleTimeString()}{" "}
              </span>
              <span className="font-semibold text-neutral-300">{d.label}</span>{" "}
              <span className={d.color ?? "text-neutral-400"}>{d.detail}</span>
            </li>
          );
        })}
      </ol>
    </aside>
  );
}
