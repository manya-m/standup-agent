"use client";

import { LiveKitRoom } from "@livekit/components-react";
import { useState } from "react";
import { Call } from "./components/Call";

export default function Home() {
  const [name, setName] = useState("");
  const [room, setRoom] = useState("daily-standup");
  const [conn, setConn] = useState<{ token: string; url: string } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  async function join(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    setLoading(true);
    try {
      const res = await fetch("/api/token", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, room }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error ?? "failed to get token");
      setConn(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }

  if (conn) {
    return (
      <LiveKitRoom
        serverUrl={conn.url}
        token={conn.token}
        connect
        audio
        video={false}
        onDisconnected={() => setConn(null)}
        className="min-h-screen"
      >
        <Call room={room} />
      </LiveKitRoom>
    );
  }

  return (
    <main className="mx-auto flex min-h-screen max-w-md flex-col justify-center gap-6 px-6">
      <div>
        <h1 className="text-2xl font-semibold">Standup Agent</h1>
        <p className="mt-2 text-sm text-neutral-400">
          Join a group call. An openly disclosed AI proxy joins too, and decides on its own
          whether, when and how to speak.
        </p>
      </div>
      <form onSubmit={join} className="flex flex-col gap-3">
        <input
          className="rounded-md border border-neutral-700 bg-neutral-900 px-3 py-2"
          placeholder="Your name"
          value={name}
          onChange={(e) => setName(e.target.value)}
          required
        />
        <input
          className="rounded-md border border-neutral-700 bg-neutral-900 px-3 py-2"
          placeholder="Room"
          value={room}
          onChange={(e) => setRoom(e.target.value)}
          pattern="[\w-]+"
          required
        />
        <button
          className="rounded-md bg-indigo-600 px-3 py-2 font-medium hover:bg-indigo-500 disabled:opacity-50"
          disabled={loading}
        >
          {loading ? "Joining…" : "Join call"}
        </button>
        {error && <p className="text-sm text-red-400">{error}</p>}
      </form>
    </main>
  );
}
