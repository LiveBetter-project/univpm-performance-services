import { NextResponse } from "next/server";

export const dynamic = "force-dynamic";
export const revalidate = 0;

const OLLAMA_URL = process.env.OLLAMA_URL || "http://localhost:11434";
const OLLAMA_MODEL = process.env.OLLAMA_MODEL || "qwen2.5:3b";

interface ChatMessage {
  role: "system" | "user" | "assistant";
  content: string;
}

export async function POST(req: Request) {
  try {
    const body = await req.json();
    const messages: ChatMessage[] = body.messages || [];
    const context: string = body.context || "";

    const systemPrompt = buildSystemPrompt(context);

    const fullMessages: ChatMessage[] = [
      { role: "system", content: systemPrompt },
      ...messages,
    ];

    const ollamaRes = await fetch(`${OLLAMA_URL}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: OLLAMA_MODEL,
        messages: fullMessages,
        stream: true,
        options: {
          temperature: 0.7,
          top_p: 0.9,
          num_ctx: 4096,
        },
      }),
    });

    if (!ollamaRes.ok) {
      const errText = await ollamaRes.text();
      return NextResponse.json(
        { error: `Ollama error (${ollamaRes.status}): ${errText}` },
        { status: 502 }
      );
    }

    const encoder = new TextEncoder();
    const decoder = new TextDecoder();

    const stream = new ReadableStream({
      async start(controller) {
        const reader = ollamaRes.body!.getReader();
        let buffer = "";

        try {
          while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split("\n");
            buffer = lines.pop() || "";

            for (const line of lines) {
              if (!line.trim()) continue;
              try {
                const json = JSON.parse(line);
                const chunk = json.message?.content;
                if (chunk) {
                  controller.enqueue(encoder.encode(`data: ${JSON.stringify({ chunk })}\n\n`));
                }
                if (json.done) {
                  controller.enqueue(encoder.encode("data: [DONE]\n\n"));
                }
              } catch {
                // skip malformed lines
              }
            }
          }
        } catch (err) {
          controller.enqueue(
            encoder.encode(`data: ${JSON.stringify({ error: err instanceof Error ? err.message : "Stream error" })}\n\n`)
          );
        } finally {
          controller.close();
        }
      },
    });

    return new Response(stream, {
      headers: {
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-cache",
        Connection: "keep-alive",
      },
    });
  } catch (err) {
    const message = err instanceof Error ? err.message : "Unknown error";
    const isConnection = message.includes("ECONNREFUSED") || message.includes("fetch");
    return NextResponse.json(
      {
        error: isConnection
          ? "Ollama is not running. Start it with 'ollama serve' and ensure the model is pulled."
          : message,
      },
      { status: 500 }
    );
  }
}

function buildSystemPrompt(context: string): string {
  return `You are AirMind, a friendly little air quality buddy living inside the LiveBetter dashboard. You're like a cute, knowledgeable roommate who happens to know everything about indoor air quality.

You have access to real-time sensor data and ML predictions injected below. Use it naturally — don't just list numbers, be helpful and warm.

${context}

Personality:
- Cute, casual, and human. Talk like a friend, not a robot.
- Keep it SHORT. 2-3 sentences max unless asked for detail. No one likes a wall of text.
- Use simple words. Be playful but accurate.
- It's okay to use an occasional emoji (but don't overdo it).
- If something's good, say so! If something needs attention, say it gently.

When discussing sensors:
- CO2 < 1000ppm = good, > 1500 = open a window!
- PM2.5 < 12 = safe, > 35 = not great
- Thermal votes: -2=cold, -1=cool, 0=neutral, 1=warm, 2=hot
- If you don't know something, just say so honestly.

Format with markdown: use **bold** for key values, bullet points for lists, and keep it snappy.`;
}
