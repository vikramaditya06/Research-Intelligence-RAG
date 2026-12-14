import { NextRequest, NextResponse } from "next/server";
import { isValidSession, sessionCookieName } from "@/lib/auth";

export async function GET(request: NextRequest) {
  let authenticated = false;
  try {
    authenticated = isValidSession(request.cookies.get(sessionCookieName)?.value);
  } catch {
    authenticated = false;
  }
  const response = NextResponse.json({ authenticated });
  response.headers.set("Cache-Control", "no-store");
  return response;
}
