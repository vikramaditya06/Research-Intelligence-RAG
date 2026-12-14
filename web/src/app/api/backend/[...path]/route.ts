import { NextRequest, NextResponse } from "next/server";
import { isValidSession, sessionCookieName } from "@/lib/auth";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const maxDuration = 300;

async function proxy(request: NextRequest, context: { params: Promise<{ path: string[] }> }) {
  let authenticated = false;
  try {
    authenticated = isValidSession(request.cookies.get(sessionCookieName)?.value);
  } catch {
    authenticated = false;
  }
  if (!authenticated) {
    return NextResponse.json({ detail: "Authentication required." }, { status: 401 });
  }

  const baseUrl = process.env.FASTAPI_URL?.replace(/\/$/, "");
  const apiToken = process.env.API_ACCESS_TOKEN;
  if (!baseUrl || !apiToken) {
    return NextResponse.json({ detail: "Backend proxy is not configured." }, { status: 503 });
  }

  const { path } = await context.params;
  const safePath = path.map((part) => encodeURIComponent(decodeURIComponent(part))).join("/");
  const target = `${baseUrl}/${safePath}${new URL(request.url).search}`;
  const headers = new Headers({ "X-API-Key": apiToken, "Accept": "application/json" });
  const contentType = request.headers.get("content-type");
  if (contentType) headers.set("Content-Type", contentType);

  const method = request.method.toUpperCase();
  const body = method === "GET" || method === "HEAD" ? undefined : Buffer.from(await request.arrayBuffer());

  try {
    const upstream = await fetch(target, {
      method,
      headers,
      body,
      cache: "no-store",
      signal: AbortSignal.timeout(285_000),
    });
    const responseHeaders = new Headers();
    const upstreamType = upstream.headers.get("content-type");
    if (upstreamType) responseHeaders.set("Content-Type", upstreamType);
    responseHeaders.set("Cache-Control", "no-store");
    return new NextResponse(upstream.body, { status: upstream.status, headers: responseHeaders });
  } catch (error) {
    const message = error instanceof Error ? error.message : "Backend unavailable";
    return NextResponse.json({ detail: `Backend request failed: ${message}` }, { status: 502 });
  }
}

export const GET = proxy;
export const POST = proxy;
export const DELETE = proxy;
