"use client";

import {
  ControlBar,
  RoomAudioRenderer,
  StartAudio,
  useIsSpeaking,
  useParticipants,
} from "@livekit/components-react";
import type { Participant } from "livekit-client";
import { AgentPanel } from "./AgentPanel";

function ParticipantCard({ p }: { p: Participant }) {
  const speaking = useIsSpeaking(p);
  const isAgent = p.attributes?.role === "ai-proxy";
  return (
    <div
      className={`flex items-center gap-3 rounded-lg border px-4 py-3 transition ${
        speaking ? "border-emerald-400 bg-emerald-400/10" : "border-neutral-800 bg-neutral-900"
      }`}
    >
      <div
        className={`flex h-10 w-10 items-center justify-center rounded-full text-sm font-semibold ${
          isAgent ? "bg-indigo-600" : "bg-neutral-700"
        }`}
      >
        {isAgent ? "AI" : (p.name || p.identity).slice(0, 2).toUpperCase()}
      </div>
      <div className="min-w-0">
        <div className="truncate font-medium">
          {p.name || p.identity}
          {p.isLocal && <span className="text-neutral-500"> (you)</span>}
        </div>
        <div className="text-xs text-neutral-500">
          {isAgent ? `AI proxy · policy: ${p.attributes?.policy ?? "?"}` : "human"}
          {speaking && " · speaking"}
        </div>
      </div>
    </div>
  );
}

export function Call({ room }: { room: string }) {
  const participants = useParticipants();
  return (
    <div className="mx-auto grid max-w-6xl gap-6 p-6 lg:grid-cols-[1fr_420px]">
      <section className="flex flex-col gap-4">
        <h2 className="text-lg font-semibold">
          Room <span className="text-neutral-400">{room}</span>
        </h2>
        <div className="grid gap-3 sm:grid-cols-2">
          {participants.map((p) => (
            <ParticipantCard key={p.identity} p={p} />
          ))}
        </div>
        <ControlBar controls={{ camera: false, screenShare: false, chat: false }} />
        <StartAudio label="Click to enable audio" />
        <RoomAudioRenderer />
      </section>
      <AgentPanel />
    </div>
  );
}
