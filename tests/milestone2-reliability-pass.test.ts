import test from "node:test";
import assert from "node:assert/strict";
import type { AddressInfo } from "node:net";
import { createApiApp } from "../server.ts";
import {
  parseSuggestionHttpResponse,
  shouldFlushBufferOnListeningTransition,
} from "../src/hooks/useResponseSuggestions.ts";
import {
  assessReconstructionOpportunity,
  buildAllFinalTurns,
  buildHistoryForSuggestionRequest,
  getTurnSessionPrefix,
  stepContinuationBuffer,
  syncContextSummaryWithTurn,
} from "../src/utils/transcriptProcessing.ts";
import { SuggestionServiceError } from "../server/suggestionService.ts";
import type { FinalizedUtterance } from "../src/types/transcription.ts";
import type { ConversationTurn } from "../src/types/suggestions.ts";

test("M2.1 Short requests and incomplete fragments remain eligible without silent confirmation", () => {
  const shortReq: ConversationTurn = {
    turnKey: "1:0",
    role: "user",
    text: "Water please",
    timestamp: "12:00:01",
    isFinal: true,
  };
  const assessed = assessReconstructionOpportunity(shortReq);
  assert.equal(assessed.shouldEvaluate, true);

  // Unconfirmed ASR must never be converted into a confirmed user: turn
  const turns = buildAllFinalTurns(
    [{ id: "1:0", turnOrder: 0, text: "I want war or please", timestamp: "12:00:01" }],
    [],
    undefined,
    { "1:0": "reconstruct" },
    undefined,
    "reconstruct",
  );
  assert.equal(turns.length, 1);
  assert.equal(turns[0].turnKey, "1:0");
  assert.equal(turns[0].turnKey.startsWith("user:"), false);
});

test("M2.2 Clarification-only reconstruction payloads parse cleanly as ready state", () => {
  const parsed = parseSuggestionHttpResponse(
    200,
    true,
    "application/json",
    JSON.stringify({
      mode: "reconstruct",
      opportunity: { shouldSuggest: true, reason: "Utterance is incomplete." },
      context: {
        currentTopic: "Incomplete request",
        summaryLine: "User started speaking but stopped.",
        discussionPoints: ["User started with 'I need the'"],
      },
      uncertaintyLevel: "uncertain",
      requiresClarification: true,
      clarificationPrompt: "What do you need?",
      suggestions: [],
    }),
  );

  assert.equal(parsed.kind, "ready");
  if (parsed.kind === "ready") {
    assert.equal(parsed.requiresClarification, true);
    assert.equal(parsed.clarificationPrompt, "What do you need?");
    assert.deepEqual(parsed.suggestions, []);
  }
});

test("M2.3 Mic interruption flushes pending fragment and reconnect isolates new session turns", () => {
  assert.equal(shouldFlushBufferOnListeningTransition("listening", "error"), true);
  assert.equal(shouldFlushBufferOnListeningTransition("listening", "idle"), true);

  const session1Tail: ConversationTurn = {
    turnKey: "1:2",
    role: "user",
    text: "I want to go",
    timestamp: "12:00:05",
    isFinal: true,
  };
  const session2First: ConversationTurn = {
    turnKey: "2:0",
    role: "user",
    text: "to the store.",
    timestamp: "12:00:06",
    isFinal: true,
  };
  assert.equal(getTurnSessionPrefix(session1Tail.turnKey), "1");
  assert.equal(getTurnSessionPrefix(session2First.turnKey), "2");

  const step = stepContinuationBuffer({
    buffer: null,
    recentUnit: { turns: [session1Tail], arrivedAtMs: 5000 },
    nextTurn: session2First,
    nowMs: 5500,
    mode: "reconstruct",
  });
  assert.equal(step.kind, "flush_now");
  assert.equal(step.mergedWithRecent, false);
  assert.deepEqual(
    step.turnsToEvaluate.map((t) => t.turnKey),
    ["2:0"],
  );
});

test("M2.4 Confirmed messages remain intact across subsequent turns and API failures", () => {
  const utterances: FinalizedUtterance[] = [
    { id: "1:0", turnOrder: 0, text: "War or please", timestamp: "12:00:01" },
    { id: "1:1", turnOrder: 1, text: "Not too cold", timestamp: "12:00:10" },
  ];
  const confirmedUserTurns: ConversationTurn[] = [
    {
      turnKey: "user:1:1000::after::1:0",
      role: "user",
      text: "Water, please.",
      timestamp: "12:00:05",
      isFinal: true,
    },
  ];
  const replaced = new Set(["1:0"]);
  const allTurns = buildAllFinalTurns(
    utterances,
    confirmedUserTurns,
    undefined,
    { "1:0": "reconstruct", "1:1": "reconstruct" },
    replaced,
    "reconstruct",
  );

  // Raw 1:0 omitted from Gemini history in favor of confirmed message, while 1:1 follows it
  assert.deepEqual(
    allTurns.map((t) => t.turnKey),
    ["user:1:1000::after::1:0", "1:1"],
  );
  const summary = syncContextSummaryWithTurn(null, confirmedUserTurns[0], {
    replacedRawTexts: ["War or please"],
  });
  assert.ok(summary?.summaryLine.includes("Water, please."));

  const history = buildHistoryForSuggestionRequest(
    allTurns,
    new Map([[confirmedUserTurns[0].turnKey, confirmedUserTurns[0].text]]),
    { hasContextSummary: true },
  );
  assert.equal(history[0].text, "Water, please.");
});

test("M2.5 API quota exhaustion (429), timeout (504->500), and missing key return clear UI errors", async () => {
  const originalGeminiKey = process.env.GEMINI_API_KEY;
  const originalAssemblyKey = process.env.ASSEMBLYAI_API_KEY;

  // 1. Quota exhaustion (429)
  process.env.GEMINI_API_KEY = "test-key";
  const quotaApp = createApiApp({
    suggestionGenerator: async () => {
      throw new SuggestionServiceError(
        "GEMINI_RATE_LIMITED",
        429,
        "Gemini suggestion quota was temporarily exceeded. Please wait a moment and try again.",
      );
    },
  });
  const quotaServer = await new Promise<ReturnType<typeof quotaApp.listen>>((r) => {
    const s = quotaApp.listen(0, "127.0.0.1", () => r(s));
  });

  try {
    const { port } = quotaServer.address() as AddressInfo;
    const res = await fetch(`http://127.0.0.1:${port}/api/suggestions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mode: "reconstruct",
        history: [],
        latestFinalUtterance: {
          turnKey: "1:0",
          role: "user",
          text: "Water please",
          timestamp: "12:00:00",
          isFinal: true,
        },
      }),
    });
    assert.equal(res.status, 429);
    const parsed = parseSuggestionHttpResponse(
      res.status,
      res.ok,
      res.headers.get("content-type"),
      await res.text(),
    );
    assert.equal(parsed.kind, "error");
    if (parsed.kind === "error") {
      assert.equal(parsed.error.code, "GEMINI_RATE_LIMITED");
      assert.match(parsed.error.message, /quota/i);
    }
  } finally {
    await new Promise<void>((r) => quotaServer.close(() => r()));
  }

  // 2. Timeout (504 mapped to proxy-safe 500 JSON) + missing AssemblyAI key (503)
  delete process.env.ASSEMBLYAI_API_KEY;
  const timeoutApp = createApiApp({
    suggestionGenerator: async () => {
      throw new SuggestionServiceError(
        "GEMINI_TIMEOUT",
        504,
        "The suggestion request timed out. Please try again.",
      );
    },
  });
  const timeoutServer = await new Promise<ReturnType<typeof timeoutApp.listen>>((r) => {
    const s = timeoutApp.listen(0, "127.0.0.1", () => r(s));
  });

  try {
    const { port } = timeoutServer.address() as AddressInfo;
    const timeoutRes = await fetch(`http://127.0.0.1:${port}/api/suggestions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mode: "reconstruct",
        history: [],
        latestFinalUtterance: {
          turnKey: "1:0",
          role: "user",
          text: "Water please",
          timestamp: "12:00:00",
          isFinal: true,
        },
      }),
    });
    assert.equal(timeoutRes.status, 500);
    const parsedTimeout = parseSuggestionHttpResponse(
      timeoutRes.status,
      timeoutRes.ok,
      timeoutRes.headers.get("content-type"),
      await timeoutRes.text(),
    );
    assert.equal(parsedTimeout.kind, "error");
    if (parsedTimeout.kind === "error") {
      assert.equal(parsedTimeout.error.code, "GEMINI_TIMEOUT");
      assert.match(parsedTimeout.error.message, /timed out/i);
    }

    const tokenRes = await fetch(`http://127.0.0.1:${port}/api/streaming-token`, {
      method: "POST",
    });
    assert.equal(tokenRes.status, 503);
    const tokenJson = (await tokenRes.json()) as { code?: string; error?: string };
    assert.equal(tokenJson.code, "AUTH_CONFIG_MISSING");
    assert.match(tokenJson.error ?? "", /ASSEMBLYAI_API_KEY/);
  } finally {
    await new Promise<void>((r) => timeoutServer.close(() => r()));
    if (originalGeminiKey === undefined) delete process.env.GEMINI_API_KEY;
    else process.env.GEMINI_API_KEY = originalGeminiKey;
    if (originalAssemblyKey === undefined) delete process.env.ASSEMBLYAI_API_KEY;
    else process.env.ASSEMBLYAI_API_KEY = originalAssemblyKey;
  }
});
