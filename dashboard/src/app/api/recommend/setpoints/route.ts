import { NextResponse } from "next/server";

export const dynamic = "force-dynamic";

const ML_BASE = process.env.API_BASE || "http://localhost:8000";

export async function POST(req: Request) {
  try {
    const body = await req.json();
    const res = await fetch(`${ML_BASE}/recommend/setpoints`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });

    const data = await res.json();
    if (!res.ok) {
      return NextResponse.json(data, { status: res.status });
    }
    return NextResponse.json(data);
  } catch (err) {
    const message = err instanceof Error ? err.message : "Unknown error";
    return NextResponse.json(
      { error: `ML API unavailable: ${message}` },
      { status: 502 }
    );
  }
}
