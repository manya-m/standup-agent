import { AccessToken } from "livekit-server-sdk";
import { NextResponse } from "next/server";

// Issues a LiveKit access token so a browser can join a room.
// The agent worker auto-joins every new room in the same LiveKit project.
export async function POST(req: Request) {
  const { LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET } = process.env;
  if (!LIVEKIT_URL || !LIVEKIT_API_KEY || !LIVEKIT_API_SECRET) {
    return NextResponse.json({ error: "LiveKit env vars are not set" }, { status: 500 });
  }

  const body = (await req.json().catch(() => ({}))) as { room?: string; name?: string };
  const room = (body.room ?? "").trim().slice(0, 64);
  const name = (body.name ?? "").trim().slice(0, 40);
  if (!room || !name || !/^[\w-]+$/.test(room)) {
    return NextResponse.json({ error: "room (letters, digits, - or _) and name are required" }, {
      status: 400,
    });
  }

  const at = new AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET, {
    identity: `${name.toLowerCase().replace(/\W+/g, "-")}-${crypto.randomUUID().slice(0, 6)}`,
    name,
    ttl: "2h",
  });
  at.addGrant({ room, roomJoin: true, canPublish: true, canSubscribe: true, canPublishData: true });

  return NextResponse.json({ token: await at.toJwt(), url: LIVEKIT_URL });
}
