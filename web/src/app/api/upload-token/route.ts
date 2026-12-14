import { NextRequest, NextResponse } from "next/server";
import { isValidSession, sessionCookieName } from "@/lib/auth";
import { createUploadToken } from "@/lib/upload-token";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function POST(request: NextRequest) {
  if (!isValidSession(request.cookies.get(sessionCookieName)?.value)) {
    return NextResponse.json({ detail: "Authentication required." }, { status: 401 });
  }

  const backend = process.env.FASTAPI_URL?.replace(/\/$/, "");
  if (!backend) {
    return NextResponse.json({ detail: "FASTAPI_URL is not configured." }, { status: 503 });
  }

  try {
    const token = createUploadToken();
    const response = NextResponse.json({
      uploadUrl: `${backend}/documents/upload`,
      token,
      expiresInSeconds: 120,
    });
    response.headers.set("Cache-Control", "no-store");
    return response;
  } catch {
    return NextResponse.json({ detail: "Direct upload is not configured correctly." }, { status: 503 });
  }
}
