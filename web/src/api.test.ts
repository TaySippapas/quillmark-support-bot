// @vitest-environment node
import { afterEach, describe, expect, it, vi } from "vitest";
import { type ChatBody, type ChatHandlers, streamChat } from "./api";

const body: ChatBody = { question: "How many?", history: [], today: "2026-03-15", previous_request: null, session_id: "s" };

/** Handlers that record each call as [event, payload]. */
function recorder() {
  const calls: [string, unknown][] = [];
  const on = (name: string) => (payload?: unknown) => void calls.push([name, payload]);
  const handlers: ChatHandlers = {
    onQueued: on("queued"), onRoute: on("route"), onData: on("data"), onCases: on("cases"),
    onWriting: on("writing"), onToken: on("token"), onDone: on("done"), onError: on("error"),
  };
  return { calls, handlers };
}

/** Make fetch answer with these chunks of a server-sent event stream. */
function serve(chunks: string[]) {
  const encoder = new TextEncoder();
  const stream = new ReadableStream({
    start(controller) {
      chunks.forEach((chunk) => controller.enqueue(encoder.encode(chunk)));
      controller.close();
    },
  });
  vi.stubGlobal("fetch", vi.fn(async () => new Response(stream)));
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("streamChat", () => {
  it("dispatches each event in order, even when one is split across chunks", async () => {
    serve([
      'event: status\ndata: {"stage": "queued"}\n\nevent: route\ndata: {"reason": "data ques',
      'tion"}\n\nevent: cases\ndata: {"cases": [{"id": "QM-C-000001"}]}\n\nevent: token\ndata: {"text": "57 "}\n\n',
      'event: done\ndata: {"text": "57 cases", "cited": []}\n\n',
    ]);
    const { calls, handlers } = recorder();
    await streamChat(body, handlers, new AbortController().signal);

    expect(calls).toEqual([
      ["queued", undefined],
      ["route", { reason: "data question" }],
      ["cases", [{ id: "QM-C-000001" }]],
      ["token", "57 "],
      ["done", { text: "57 cases", cited: [] }],
    ]);
  });

  it("handles \\r\\n line endings, also when a chunk ends between \\r and \\n", async () => {
    // The first chunk ends inside the blank line that separates the two events: "...\r\n\r" + "\n..."
    serve(['event: token\r\ndata: {"text": "Hi"}\r\n\r', '\nevent: token\r\ndata: {"text": " there"}\r\n\r\n']);
    const { calls, handlers } = recorder();
    await streamChat(body, handlers, new AbortController().signal);

    expect(calls).toEqual([["token", "Hi"], ["token", " there"]]);
  });

  it("ignores keep-alive comments", async () => {
    serve([': ping\n\nevent: writing\ndata: {}\n\n: ping\n\n']);
    const { calls, handlers } = recorder();
    await streamChat(body, handlers, new AbortController().signal);

    expect(calls).toEqual([["writing", undefined]]);
  });

  it("passes on an error the server sends mid-stream", async () => {
    serve(['event: error\ndata: {"message": "The model ran out of memory"}\n\n']);
    const { calls, handlers } = recorder();
    await streamChat(body, handlers, new AbortController().signal);

    expect(calls).toEqual([["error", "The model ran out of memory"]]);
  });

  it("throws the server's reason when it refuses the question", async () => {
    const refusal = JSON.stringify({ detail: "The model is still loading" });
    vi.stubGlobal("fetch", vi.fn(async () => new Response(refusal, { status: 503 })));

    await expect(streamChat(body, recorder().handlers, new AbortController().signal))
      .rejects.toThrow("The model is still loading");
  });

  it("sends the question as JSON to /api/chat", async () => {
    serve([]);
    await streamChat(body, recorder().handlers, new AbortController().signal);

    const [url, init] = vi.mocked(fetch).mock.calls[0];
    expect(url).toBe("/api/chat");
    expect(JSON.parse(init?.body as string)).toEqual(body);
  });
});
