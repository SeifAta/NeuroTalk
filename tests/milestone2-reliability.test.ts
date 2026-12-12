import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type { AddressInfo } from "node:net";
import { build as viteBuild, createServer as createViteServer } from "vite";
import type { FinalizedUtterance } from "../src/types/transcription.ts";
import type { ConversationTurn } from "../src/types/suggestions.ts";
import {
  assessResponseOpportunity,
  buildAllFinalTurns,
  buildHistoryForSuggestionRequest,
  buildLiveConversationContext,
  classifyPartialSignal,
  syncContextSummaryWithTurn,
} from "../src/utils/transcriptProcessing.ts";
import {
  createDraftGuard,
  EARLY_ASSESSMENT_DEBOUNCE_MS,
  parseSuggestionHttpResponse,
} from "../src/hooks/useResponseSuggestions.ts";
import {
  buildStreamingTranscriberParams,
  EXPERIMENTAL_ENDPOINTING_CONFIG,
} from "../src/hooks/useSpeechTranscription.ts";
import {
  generateContextSuggestions,
  mapProviderException,
  parseAndNormalizeGeminiSuggestionText,
  SuggestionServiceError,
} from "../server/suggestionService.ts";
import {
  computeBuildFingerprint,
  SERVER_BOOT_ID,
  SERVER_STARTED_AT,
} from "../server/versionInfo.ts";
import {
  createApiApp,
  toProxySafeSuggestionErrorStatus,
  validateSuggestionPayload,
} from "../server.ts";

test("1. Confirmation idempotency: synchronous double-consume only yields one user turn", () => {
  const guard = createDraftGuard();
  guard.stage("turn1:cand:1", "  That works for me.  ");

  const first = guard.consumeForConfirmation("turn1", "12:00:05");
  const second = guard.consumeForConfirmation("turn1", "12:00:05");

  assert.ok(first, "First confirmation should return a user turn");
  assert.equal(first.text, "That works for me.");
  assert.equal(first.role, "user");
  assert.equal(second, null, "Second synchronous confirmation must be ignored");
  assert.equal(guard.getCurrent(), null);
});

test("2. Chronological ordering: multiple confirmed replies on the same speaker turn keep confirmation order", () => {
  const finalized: FinalizedUtterance[] = [
    {
      id: "spk-1",
      turnOrder: 1,
      text: "Do you want coffee or tea?",
      timestamp: "12:00:01",
    },
    {
      id: "spk-2",
      turnOrder: 2,
      text: "Take your time.",
      timestamp: "12:00:10",
    },
  ];

  const userTurns: ConversationTurn[] = [
    {
      turnKey: "user:1:1000::after::spk-1",
      role: "user",
      text: "Coffee, please.",
      timestamp: "12:00:02",
      isFinal: true,
    },
    {
      turnKey: "user:2:1000::after::spk-1",
      role: "user",
      text: "With oat milk.",
      timestamp: "12:00:03",
      isFinal: true,
    },
    {
      turnKey: "user:3:1001::after::spk-1",
      role: "user",
      text: "Thank you.",
      timestamp: "12:00:04",
      isFinal: true,
    },
  ];

  const live = buildLiveConversationContext(finalized, userTurns, "Sounds good");
  assert.deepEqual(
    live.turns.map((t) => t.text),
    [
      "Do you want coffee or tea?",
      "Coffee, please.",
      "With oat milk.",
      "Thank you.",
      "Take your time.",
      "Sounds good",
    ],
  );
  assert.equal(live.turns[live.turns.length - 1].isFinal, false);
});

test("3. Draft consistency: rejecting a staged or edited candidate clears its draft", () => {
  const guard = createDraftGuard();
  guard.stage("turn1:cand:2", "Initial suggestion");
  // Simulate editing the same candidate
  guard.stage("turn1:cand:2", "Edited suggestion");

  assert.equal(guard.clearIfRejected("turn1:cand:1"), false);
  assert.equal(guard.getCurrent()?.text, "Edited suggestion");

  assert.equal(guard.clearIfRejected("turn1:cand:2"), true);
  assert.equal(guard.getCurrent(), null);
  assert.equal(guard.consumeForConfirmation("turn1", "12:01:00"), null);
});

test("4. Context-summary synchronization: confirmed replies and skipped turns sync without extra Gemini calls and stay in request history", () => {
  const baseSummary = {
    currentTopic: "Lunch plans",
    summaryLine: "Speaker asked where to get lunch.",
    discussionPoints: ["Speaker asked where to get lunch."],
  };

  const skippedAck: ConversationTurn = {
    turnKey: "spk-5",
    role: "speaker",
    text: "Yeah.",
    timestamp: "12:02:00",
    isFinal: true,
  };
  const afterSkip = syncContextSummaryWithTurn(baseSummary, skippedAck);
  assert.ok(afterSkip);
  assert.ok(afterSkip.discussionPoints.includes('Speaker noted: "Yeah."'));

  const pureFiller: ConversationTurn = {
    turnKey: "spk-6",
    role: "speaker",
    text: "Um, uh, you know",
    timestamp: "12:02:05",
    isFinal: true,
  };
  const afterFiller = syncContextSummaryWithTurn(afterSkip, pureFiller);
  assert.deepEqual(afterFiller, afterSkip);

  const confirmedReply: ConversationTurn = {
    turnKey: "user:1:2000::after::spk-5",
    role: "user",
    text: "Let's go to the cafe down the street.",
    timestamp: "12:02:10",
    isFinal: true,
  };
  const afterConfirm = syncContextSummaryWithTurn(afterFiller, confirmedReply);
  assert.ok(afterConfirm);
  assert.match(afterConfirm.summaryLine, /User replied:/);
  assert.ok(
    afterConfirm.discussionPoints.some((p) =>
      p.includes("Let's go to the cafe down the street."),
    ),
  );

  // Ensure unsummarized turns older than 14 turns are retained for the next Gemini call
  const utterances: FinalizedUtterance[] = Array.from(
    { length: 18 },
    (_, i) => ({
      id: `spk-${i + 1}`,
      turnOrder: i + 1,
      text: `Utterance number ${i + 1}`,
      timestamp: `12:00:${String(i).padStart(2, "0")}`,
    }),
  );
  const allTurns = buildAllFinalTurns(utterances, [
    {
      turnKey: "user:1:3000::after::spk-2",
      role: "user",
      text: "Confirmed early reply",
      timestamp: "12:00:02",
      isFinal: true,
    },
  ]);

  const summarized = new Map<string, string>([
    ["spk-1", "Utterance number 1"],
  ]);
  const forRequest = buildHistoryForSuggestionRequest(allTurns, summarized);
  assert.ok(
    forRequest.some((t) => t.text === "Confirmed early reply"),
    "Unsummarized confirmed reply beyond 14-turn window must still be included",
  );
  assert.ok(
    forRequest.some((t) => t.turnKey === "spk-2"),
    "Unsummarized skipped turn beyond 14-turn window must still be included",
  );
});

test("5. Server-side validation: strict HTTP rejection of malformed JSON, arrays, non-final history, and oversized payloads", async () => {
  const app = createApiApp();
  const server = await new Promise<ReturnType<typeof app.listen>>((resolve) => {
    const s = app.listen(0, "127.0.0.1", () => resolve(s));
  });

  try {
    const { port } = server.address() as AddressInfo;
    const baseUrl = `http://127.0.0.1:${port}`;

    // 5a. Malformed raw JSON -> JSON 400 MALFORMED_JSON
    const malformedRes = await fetch(`${baseUrl}/api/suggestions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{not-valid-json",
    });
    assert.equal(malformedRes.status, 400);
    assert.match(malformedRes.headers.get("content-type") ?? "", /application\/json/);
    const malformedBody = (await malformedRes.json()) as { code?: string };
    assert.equal(malformedBody.code, "MALFORMED_JSON");

    // 5b. Top-level array -> 400 INVALID_PAYLOAD
    const arrayRes = await fetch(`${baseUrl}/api/suggestions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify([]),
    });
    assert.equal(arrayRes.status, 400);
    const arrayBody = (await arrayRes.json()) as { code?: string };
    assert.equal(arrayBody.code, "INVALID_PAYLOAD");

    // 5c. Non-final turn inside history -> 400 FINAL_UTTERANCE_REQUIRED
    const nonFinalHistRes = await fetch(`${baseUrl}/api/suggestions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        history: [
          {
            turnKey: "t-partial",
            role: "speaker",
            text: "developing partial",
            timestamp: "Live",
            isFinal: false,
          },
        ],
        latestFinalUtterance: {
          turnKey: "t-final",
          role: "speaker",
          text: "Do you want tea?",
          timestamp: "12:00:01",
          isFinal: true,
        },
      }),
    });
    assert.equal(nonFinalHistRes.status, 400);
    const nonFinalHistBody = (await nonFinalHistRes.json()) as { code?: string };
    assert.equal(nonFinalHistBody.code, "FINAL_UTTERANCE_REQUIRED");

    // 5d. Oversized turn text (> 2000 chars) -> 400 PAYLOAD_TOO_LARGE
    const oversizedTextRes = await fetch(`${baseUrl}/api/suggestions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        history: [],
        latestFinalUtterance: {
          turnKey: "t-big",
          role: "speaker",
          text: "a".repeat(2001),
          timestamp: "12:00:01",
          isFinal: true,
        },
      }),
    });
    assert.equal(oversizedTextRes.status, 400);
    const oversizedTextBody = (await oversizedTextRes.json()) as { code?: string };
    assert.equal(oversizedTextBody.code, "PAYLOAD_TOO_LARGE");

    // 5e. Excessive history (> 24 turns) -> 400 PAYLOAD_TOO_LARGE
    const excessiveHistory = Array.from({ length: 25 }, (_, i) => ({
      turnKey: `h-${i}`,
      role: "speaker",
      text: `Turn ${i}`,
      timestamp: "12:00:00",
      isFinal: true,
    }));
    const excessiveHistRes = await fetch(`${baseUrl}/api/suggestions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        history: excessiveHistory,
        latestFinalUtterance: excessiveHistory[24],
      }),
    });
    assert.equal(excessiveHistRes.status, 400);
    const excessiveHistBody = (await excessiveHistRes.json()) as { code?: string };
    assert.equal(excessiveHistBody.code, "PAYLOAD_TOO_LARGE");

    // 5f. Oversized activePartialText (> 1000 chars) -> 400 PAYLOAD_TOO_LARGE
    const oversizedPartialRes = await fetch(`${baseUrl}/api/suggestions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        history: [],
        latestFinalUtterance: {
          turnKey: "t-ok",
          role: "speaker",
          text: "Are you free?",
          timestamp: "12:00:01",
          isFinal: true,
        },
        activePartialText: "x".repeat(1001),
      }),
    });
    assert.equal(oversizedPartialRes.status, 400);
    const oversizedPartialBody = (await oversizedPartialRes.json()) as {
      code?: string;
    };
    assert.equal(oversizedPartialBody.code, "PAYLOAD_TOO_LARGE");

    // 5g. Unknown /api route still returns JSON (never HTML fallback)
    const unknownApiRes = await fetch(`${baseUrl}/api/does-not-exist`, {
      method: "POST",
    });
    assert.equal(unknownApiRes.status, 404);
    assert.match(unknownApiRes.headers.get("content-type") ?? "", /application\/json/);
    const unknownApiBody = (await unknownApiRes.json()) as { code?: string };
    assert.equal(unknownApiBody.code, "API_NOT_FOUND");

    // 5h. Valid payload passes validation cleanly
    const validCheck = validateSuggestionPayload({
      history: [
        {
          turnKey: "t-1",
          role: "speaker",
          text: "Would you like coffee?",
          timestamp: "12:00:00",
          isFinal: true,
        },
      ],
      latestFinalUtterance: {
        turnKey: "t-1",
        role: "speaker",
        text: "Would you like coffee?",
        timestamp: "12:00:00",
        isFinal: true,
      },
      previousContextSummary: {
        currentTopic: "Coffee",
        summaryLine: "Speaker offered coffee.",
        discussionPoints: ["Speaker offered coffee."],
      },
    });
    assert.equal(validCheck.ok, true);
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});

test("6. shouldSuggest: false always produces 0 candidates and a successful evaluation, even with spurious Gemini candidates", () => {
  const spuriousOutput = JSON.stringify({
    opportunity: {
      shouldSuggest: false,
      reason: "Speaker shifted to an unrelated anecdote with no active prompt.",
    },
    context: {
      currentTopic: "Dog chasing a squirrel",
      summaryLine: "Speaker shifted from coffee plans to a story about their dog.",
      discussionPoints: ["Speaker shared a dog story"],
    },
    candidates: [
      { text: "That is funny!", intentLabel: "React", relevanceScore: 0.7 },
      { text: "What happened next?", intentLabel: "Follow up", relevanceScore: 0.6 },
    ],
  });

  const normalized = parseAndNormalizeGeminiSuggestionText(spuriousOutput, "spk-9");
  assert.equal(normalized.opportunity.shouldSuggest, false);
  assert.deepEqual(normalized.suggestions, []);

  // Client HTTP parsing treats shouldSuggest: false as no_opportunity, never an error
  const parsedClient = parseSuggestionHttpResponse(
    200,
    true,
    "application/json",
    JSON.stringify(normalized),
  );
  assert.equal(parsedClient.kind, "no_opportunity");
  assert.deepEqual(parsedClient.suggestions, []);
});

test("7. Genuine API failures (503 unavailable, malformed JSON, proxy HTML 502/504, bounded retries) surface errors cleanly without converting to empty success", async () => {
  // 7a. 503 UNAVAILABLE maps cleanly to GEMINI_SERVICE_UNAVAILABLE
  const mapped503 = mapProviderException({
    status: 503,
    message: '{"error":{"code":503,"message":"This model is currently experiencing high demand.","status":"UNAVAILABLE"}}',
  });
  assert.equal(mapped503.code, "GEMINI_SERVICE_UNAVAILABLE");
  assert.equal(mapped503.status, 503);

  // 7b. Client parser never converts 502/504 HTML proxy error or 200 malformed payload into no_opportunity
  const html504 = parseSuggestionHttpResponse(
    504,
    false,
    "text/html",
    "<html><body>504 Gateway Timeout</body></html>",
  );
  assert.equal(html504.kind, "error");
  assert.equal(html504.error.code, "HTTP_504");

  const api503 = parseSuggestionHttpResponse(
    503,
    false,
    "application/json",
    JSON.stringify({
      error: "The Gemini suggestion model is temporarily busy.",
      code: "GEMINI_SERVICE_UNAVAILABLE",
    }),
  );
  assert.equal(api503.kind, "error");
  assert.equal(api503.error.code, "GEMINI_SERVICE_UNAVAILABLE");

  const malformed200 = parseSuggestionHttpResponse(
    200,
    true,
    "application/json",
    "{broken",
  );
  assert.equal(malformed200.kind, "error");
  assert.equal(malformed200.error.code, "MALFORMED_JSON");

  const missingOpportunity = parseSuggestionHttpResponse(
    200,
    true,
    "application/json",
    JSON.stringify({ context: { currentTopic: "Test", summaryLine: "Test", discussionPoints: [] } }),
  );
  assert.equal(missingOpportunity.kind, "error");

  // 7c. Bounded retry succeeds if transient 503 recovers within budget
  let calls = 0;
  const samplePayload = {
    history: [],
    latestFinalUtterance: {
      turnKey: "t-1",
      role: "speaker" as const,
      text: "What time works for you?",
      timestamp: "12:00:00",
      isFinal: true,
    },
  };
  const recovered = await generateContextSuggestions("dummy-key", samplePayload, {
    totalBudgetMs: 6000,
    perAttemptTimeoutMs: 4000,
    retryBackoffMs: 10,
    invokeAttempt: async () => {
      calls += 1;
      if (calls === 1) {
        throw { status: 503, message: "UNAVAILABLE" };
      }
      return {
        opportunity: { shouldSuggest: false, reason: "Evaluated cleanly." },
        context: {
          currentTopic: "Scheduling",
          summaryLine: "Brief exchange.",
          discussionPoints: [],
        },
        suggestions: [],
      };
    },
  });
  assert.equal(calls, 2);
  assert.equal(recovered.opportunity.shouldSuggest, false);

  // 7d. Retry is skipped when remaining budget is too tight to avoid proxy timeout stacking
  let slowCalls = 0;
  await assert.rejects(
    () =>
      generateContextSuggestions("dummy-key", samplePayload, {
        totalBudgetMs: 1200,
        perAttemptTimeoutMs: 1000,
        retryBackoffMs: 10,
        invokeAttempt: async () => {
          slowCalls += 1;
          throw new SuggestionServiceError(
            "GEMINI_SERVICE_UNAVAILABLE",
            503,
            "Busy",
          );
        },
      }),
    (err: unknown) =>
      err instanceof SuggestionServiceError &&
      err.code === "GEMINI_SERVICE_UNAVAILABLE",
  );
  assert.equal(slowCalls, 1, "Must not launch a second attempt when remaining budget is below MIN_RETRY_REMAINING_MS");
});

test("8. Conversational context: topic changes after unanswered questions and context-dependent short acknowledgments", () => {
  // Unanswered question followed by an unrelated story supersedes the old question
  const unansweredQuestion: ConversationTurn = {
    turnKey: "spk-1",
    role: "speaker",
    text: "Are we still meeting on Thursday?",
    timestamp: "12:00:01",
    isFinal: true,
  };
  const unrelatedStory: ConversationTurn = {
    turnKey: "spk-2",
    role: "speaker",
    text: "Oh by the way, my dog chased a squirrel up an oak tree this morning.",
    timestamp: "12:00:08",
    isFinal: true,
  };
  const trailingAck: ConversationTurn = {
    turnKey: "spk-3",
    role: "speaker",
    text: "Yeah.",
    timestamp: "12:00:11",
    isFinal: true,
  };

  const backchannelAfterShift = assessResponseOpportunity(trailingAck, [
    unansweredQuestion,
    unrelatedStory,
  ]);
  assert.equal(backchannelAfterShift.isShortAcknowledgment, true);
  assert.equal(backchannelAfterShift.hasPendingPromptInHistory, false);
  assert.equal(backchannelAfterShift.shouldEvaluate, false);

  // Short acknowledgment immediately after an active question MUST still be evaluated
  const openQuestion: ConversationTurn = {
    turnKey: "spk-10",
    role: "speaker",
    text: "Did you want to meet at noon?",
    timestamp: "12:01:00",
    isFinal: true,
  };
  const ackToQuestion: ConversationTurn = {
    turnKey: "spk-11",
    role: "speaker",
    text: "Right.",
    timestamp: "12:01:03",
    isFinal: true,
  };
  const activePromptAck = assessResponseOpportunity(ackToQuestion, [
    openQuestion,
  ]);
  assert.equal(activePromptAck.isShortAcknowledgment, true);
  assert.equal(activePromptAck.hasPendingPromptInHistory, true);
  assert.equal(activePromptAck.shouldEvaluate, true);

  // Fillers and disfluencies remain verbatim in conversation context
  const liveWithFillers = buildLiveConversationContext(
    [
      {
        id: "spk-f1",
        turnOrder: 1,
        text: "Um, well, you know, I mean we could go later.",
        timestamp: "12:02:00",
      },
    ],
    [],
    "uh, maybe around three?",
  );
  assert.equal(
    liveWithFillers.turns[0].text,
    "Um, well, you know, I mean we could go later.",
  );
  assert.equal(liveWithFillers.turns[1].text, "uh, maybe around three?");
});

test("9. Partial transcripts: immediate context display, single-slot merge on finalization, and debounced early signal config", () => {
  assert.ok(EARLY_ASSESSMENT_DEBOUNCE_MS >= 300);
  assert.equal(classifyPartialSignal("um"), "none");
  assert.equal(classifyPartialSignal("Are you free"), "developing_question");
  assert.equal(classifyPartialSignal("Let me know when"), "developing_request");
  assert.equal(
    classifyPartialSignal("I went to the store earlier"),
    "developing_statement",
  );

  // Partial updates share one active slot and disappear cleanly once finalized
  const withPartial = buildLiveConversationContext([], [], "Are you free later");
  assert.equal(withPartial.hasActivePartial, true);
  assert.equal(withPartial.turns.length, 1);
  assert.equal(withPartial.turns[0].turnKey, "active-partial-turn");

  const afterFinalize = buildLiveConversationContext(
    [
      {
        id: "1:0",
        turnOrder: 0,
        text: "Are you free later",
        timestamp: "12:03:00",
      },
    ],
    [],
    "Are you free later",
  );
  assert.equal(afterFinalize.turns.length, 1);
  assert.equal(afterFinalize.turns[0].isFinal, true);
});

test("10. Experimental AssemblyAI endpointing config preserves audio/model settings while tuning turn silence", () => {
  assert.deepEqual(EXPERIMENTAL_ENDPOINTING_CONFIG, {
    minTurnSilence: 700,
    maxTurnSilence: 2200,
    endOfTurnConfidenceThreshold: 0.7,
  });

  const params = buildStreamingTranscriberParams("test-token");
  assert.equal(params.sampleRate, 16000);
  assert.equal(params.encoding, "pcm_s16le");
  assert.equal(params.speechModel, "assemblyai-stt-3-7-realtime");
  assert.deepEqual(params.languageCodes, ["en"]);
  assert.equal(params.minTurnSilence, 700);
  assert.equal(params.maxTurnSilence, 2200);
  assert.equal(params.endOfTurnConfidenceThreshold, 0.7);
});

test("11. Proxy redirect & HTML responses produce explicit session-verification errors (never Gemini errors or no_opportunity)", () => {
  // 11a. Browser Fetch opaqueredirect (status: 0, ok: false, responseType: 'opaqueredirect')
  const opaqueRedirect = parseSuggestionHttpResponse(0, false, null, "", {
    responseType: "opaqueredirect",
    redirected: false,
  });
  assert.equal(opaqueRedirect.kind, "error");
  assert.equal(opaqueRedirect.error.code, "PROXY_AUTH_REDIRECT");
  assert.match(opaqueRedirect.error.message, /Reload the preview/i);

  // 11b. Direct 302 redirect status
  const status302 = parseSuggestionHttpResponse(302, false, "text/html", "");
  assert.equal(status302.kind, "error");
  assert.equal(status302.error.code, "PROXY_AUTH_REDIRECT");

  // 11c. Followed redirect ending on 200 HTML page (e.g., /__cookie_check.html)
  const followedHtml = parseSuggestionHttpResponse(
    200,
    true,
    "text/html",
    '<html><head><title>Check</title><script src="/_aistudio-iframe.js"></script></head></html>',
    { redirected: true, responseType: "basic" },
  );
  assert.equal(followedHtml.kind, "error");
  assert.equal(followedHtml.error.code, "PROXY_AUTH_REDIRECT");

  // 11d. Direct 200 HTML response without redirected flag
  const directHtml200 = parseSuggestionHttpResponse(
    200,
    true,
    "text/html; charset=utf-8",
    "<!DOCTYPE html><html><body>__cookie_check</body></html>",
  );
  assert.equal(directHtml200.kind, "error");
  assert.equal(directHtml200.error.code, "PROXY_AUTH_REDIRECT");

  // 11e. Normal JSON 200 success (3 suggestions) & JSON 504 remain distinct
  const readyJson = parseSuggestionHttpResponse(
    200,
    true,
    "application/json",
    JSON.stringify({
      opportunity: { shouldSuggest: true, reason: "Direct question." },
      context: {
        currentTopic: "Club visit",
        summaryLine: "Speaker asked if the user enjoyed their time.",
        discussionPoints: ["Asked about club visit"],
      },
      suggestions: [
        { id: "1:cand:1", rank: 1, text: "Yes, I had a great time.", relevanceScore: 0.9 },
        { id: "1:cand:2", rank: 2, text: "It was nice, though a bit loud.", relevanceScore: 0.85 },
        { id: "1:cand:3", rank: 3, text: "Yeah, it was fun catching up with friends.", relevanceScore: 0.8 },
      ],
    }),
  );
  assert.equal(readyJson.kind, "ready");
  assert.equal(readyJson.suggestions.length, 3);

  const timeoutJson504 = parseSuggestionHttpResponse(
    504,
    false,
    "application/json",
    JSON.stringify({
      error: "The suggestion request timed out. Please try again.",
      code: "GEMINI_TIMEOUT",
    }),
  );
  assert.equal(timeoutJson504.kind, "error");
  assert.equal(timeoutJson504.error.code, "GEMINI_TIMEOUT");
});

test("12. /api/health returns server startup/build identifier separately from suggestion generation", async () => {
  const app = createApiApp();
  const server = await new Promise<ReturnType<typeof app.listen>>((resolve) => {
    const s = app.listen(0, "127.0.0.1", () => resolve(s));
  });

  try {
    const { port } = server.address() as AddressInfo;
    const res = await fetch(`http://127.0.0.1:${port}/api/health`);
    assert.equal(res.status, 200);
    assert.match(res.headers.get("content-type") ?? "", /application\/json/);
    const body = (await res.json()) as {
      ok?: boolean;
      serverBootId?: string;
      startedAt?: string;
      mode?: string;
    };
    assert.equal(body.ok, true);
    assert.equal(body.serverBootId, SERVER_BOOT_ID);
    assert.equal(body.startedAt, SERVER_STARTED_AT);
    assert.ok(typeof body.mode === "string" && body.mode.length > 0);
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});

test("13. /api/suggestions translates 502/503/504 into HTTP 500 JSON while preserving exact error and code", async () => {
  assert.equal(toProxySafeSuggestionErrorStatus(502), 500);
  assert.equal(toProxySafeSuggestionErrorStatus(503), 500);
  assert.equal(toProxySafeSuggestionErrorStatus(504), 500);
  assert.equal(toProxySafeSuggestionErrorStatus(400), 400);
  assert.equal(toProxySafeSuggestionErrorStatus(401), 401);
  assert.equal(toProxySafeSuggestionErrorStatus(429), 429);
  assert.equal(toProxySafeSuggestionErrorStatus(200), 200);

  const validRequest = {
    history: [],
    latestFinalUtterance: {
      turnKey: "spk-50x",
      role: "speaker",
      text: "Did you enjoy your time?",
      timestamp: "12:05:00",
      isFinal: true,
    },
  };

  const cases = [
    {
      upstreamStatus: 502,
      code: "GEMINI_MALFORMED_RESPONSE",
      message: "Gemini returned malformed structured JSON.",
    },
    {
      upstreamStatus: 503,
      code: "GEMINI_SERVICE_UNAVAILABLE",
      message: "The Gemini suggestion model is temporarily busy. Please try again in a moment.",
    },
    {
      upstreamStatus: 504,
      code: "GEMINI_TIMEOUT",
      message: "The Gemini suggestion request timed out. Please try again.",
    },
  ] as const;

  const originalKey = process.env.GEMINI_API_KEY;
  process.env.GEMINI_API_KEY = "test-gemini-key";

  try {
    for (const c of cases) {
      const app = createApiApp({
        suggestionGenerator: async () => {
          throw new SuggestionServiceError(c.code, c.upstreamStatus, c.message);
        },
      });
      const server = await new Promise<ReturnType<typeof app.listen>>((resolve) => {
        const s = app.listen(0, "127.0.0.1", () => resolve(s));
      });
      try {
        const { port } = server.address() as AddressInfo;
        const res = await fetch(`http://127.0.0.1:${port}/api/suggestions`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(validRequest),
        });
        assert.equal(res.status, 500);
        assert.match(res.headers.get("content-type") ?? "", /application\/json/);
        const body = (await res.json()) as { error?: string; code?: string };
        assert.equal(body.code, c.code);
        assert.equal(body.error, c.message);

        const clientParsed = parseSuggestionHttpResponse(
          res.status,
          res.ok,
          res.headers.get("content-type"),
          JSON.stringify(body),
        );
        assert.equal(clientParsed.kind, "error");
        assert.equal(clientParsed.error.code, c.code);
        assert.equal(clientParsed.error.message, c.message);
      } finally {
        await new Promise<void>((resolve) => server.close(() => resolve()));
      }
    }

    // Missing GEMINI_API_KEY (upstream 503) also returns HTTP 500 JSON with GEMINI_CONFIG_MISSING
    delete process.env.GEMINI_API_KEY;
    const missingKeyApp = createApiApp();
    const missingKeyServer = await new Promise<ReturnType<typeof missingKeyApp.listen>>(
      (resolve) => {
        const s = missingKeyApp.listen(0, "127.0.0.1", () => resolve(s));
      },
    );
    try {
      const { port } = missingKeyServer.address() as AddressInfo;
      const res = await fetch(`http://127.0.0.1:${port}/api/suggestions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(validRequest),
      });
      assert.equal(res.status, 500);
      assert.match(res.headers.get("content-type") ?? "", /application\/json/);
      const body = (await res.json()) as { error?: string; code?: string };
      assert.equal(body.code, "GEMINI_CONFIG_MISSING");
      assert.match(body.error ?? "", /GEMINI_API_KEY/);
    } finally {
      await new Promise<void>((resolve) => missingKeyServer.close(() => resolve()));
    }
  } finally {
    if (originalKey === undefined) {
      delete process.env.GEMINI_API_KEY;
    } else {
      process.env.GEMINI_API_KEY = originalKey;
    }
  }
});

test("14. Client parser distinguishes warmup.html (SERVER_UNAVAILABLE_HTML) from auth redirects (PROXY_AUTH_REDIRECT)", () => {
  const warmupHtml = `<!DOCTYPE html>
<html>
<head><title>Starting Server...</title></head>
<body><h1>Starting Server...</h1></body>
</html>`;

  const warmupResult = parseSuggestionHttpResponse(
    200,
    true,
    "text/html; charset=utf-8",
    warmupHtml,
  );
  assert.equal(warmupResult.kind, "error");
  assert.equal(warmupResult.error.code, "SERVER_UNAVAILABLE_HTML");
  assert.doesNotMatch(warmupResult.error.message, /Reload the preview/i);

  const authHtml = `<!DOCTYPE html>
<html>
<head><title>Cookie check</title><script src="/_aistudio-iframe.js"></script></head>
<body>__cookie_check</body>
</html>`;

  const authResult = parseSuggestionHttpResponse(
    200,
    true,
    "text/html; charset=utf-8",
    authHtml,
  );
  assert.equal(authResult.kind, "error");
  assert.equal(authResult.error.code, "PROXY_AUTH_REDIRECT");
  assert.match(authResult.error.message, /Reload the preview/i);
});

test("15. Deterministic build ID: identical source trees and separate module evaluations produce identical SHA-256 build IDs", async () => {
  assert.match(
    SERVER_BOOT_ID,
    /^[0-9a-f]{64}$/,
    "SERVER_BOOT_ID must be a 64-char SHA-256 hex digest",
  );

  // Separate runtime contexts (native Node 22 vs tsx) must produce the exact same SERVER_BOOT_ID
  // while keeping SERVER_STARTED_AT as an independent startup timestamp.
  const nodeOutput = execFileSync(
    process.execPath,
    [
      "--input-type=module",
      "-e",
      "import('./server/versionInfo.ts').then(m => console.log(JSON.stringify({ id: m.SERVER_BOOT_ID, startedAt: m.SERVER_STARTED_AT })))",
    ],
    { encoding: "utf8" },
  ).trim();
  const nodeParsed = JSON.parse(nodeOutput) as { id: string; startedAt: string };
  assert.equal(nodeParsed.id, SERVER_BOOT_ID);
  assert.notEqual(nodeParsed.startedAt, SERVER_STARTED_AT);

  // Identical source trees in two separate directories produce identical fingerprints
  const tmpBase = fs.mkdtempSync(path.join(os.tmpdir(), "neurotalk-buildid-"));
  try {
    const treeA = path.join(tmpBase, "treeA");
    const treeB = path.join(tmpBase, "treeB");
    for (const root of [treeA, treeB]) {
      fs.mkdirSync(path.join(root, "src"), { recursive: true });
      fs.mkdirSync(path.join(root, "server"), { recursive: true });
    }
    // Write files in different orders to ensure deterministic sorting
    fs.writeFileSync(path.join(treeA, "package.json"), '{"name":"nt"}\n');
    fs.writeFileSync(path.join(treeA, "src", "App.tsx"), "export const x = 1;\n");
    fs.writeFileSync(path.join(treeA, "server", "a.ts"), "export const a = 1;\n");

    fs.writeFileSync(path.join(treeB, "server", "a.ts"), "export const a = 1;\n");
    fs.writeFileSync(path.join(treeB, "src", "App.tsx"), "export const x = 1;\n");
    fs.writeFileSync(path.join(treeB, "package.json"), '{"name":"nt"}\n');

    const idA = computeBuildFingerprint(treeA);
    const idB = computeBuildFingerprint(treeB);
    assert.match(idA, /^[0-9a-f]{64}$/);
    assert.equal(idA, idB);
  } finally {
    fs.rmSync(tmpBase, { recursive: true, force: true });
  }

  // Repeated /api/health calls return the cached boot ID without recomputation drift
  const app = createApiApp();
  const server = await new Promise<ReturnType<typeof app.listen>>((resolve) => {
    const s = app.listen(0, "127.0.0.1", () => resolve(s));
  });
  try {
    const { port } = server.address() as AddressInfo;
    const res1 = await fetch(`http://127.0.0.1:${port}/api/health`);
    const res2 = await fetch(`http://127.0.0.1:${port}/api/health`);
    const body1 = (await res1.json()) as { serverBootId: string; startedAt: string };
    const body2 = (await res2.json()) as { serverBootId: string; startedAt: string };
    assert.equal(body1.serverBootId, SERVER_BOOT_ID);
    assert.equal(body2.serverBootId, SERVER_BOOT_ID);
    assert.equal(body1.startedAt, SERVER_STARTED_AT);
    assert.equal(body2.startedAt, SERVER_STARTED_AT);
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});

test("16. Build ID sensitivity: relevant source changes update the fingerprint while excluded generated/transient files do not", () => {
  const tmpBase = fs.mkdtempSync(path.join(os.tmpdir(), "neurotalk-sensitivity-"));
  try {
    fs.mkdirSync(path.join(tmpBase, "src"), { recursive: true });
    fs.mkdirSync(path.join(tmpBase, "server"), { recursive: true });
    fs.writeFileSync(path.join(tmpBase, "package.json"), '{"name":"nt"}\n');
    fs.writeFileSync(path.join(tmpBase, "index.html"), "<html></html>\n");
    fs.writeFileSync(path.join(tmpBase, "src", "App.tsx"), "export default function App() { return null; }\n");
    fs.writeFileSync(path.join(tmpBase, "server.ts"), "export const ok = true;\n");

    const baselineId = computeBuildFingerprint(tmpBase);

    // Excluded directories and transient files must not change the fingerprint
    fs.mkdirSync(path.join(tmpBase, "dist", "assets"), { recursive: true });
    fs.writeFileSync(path.join(tmpBase, "dist", "assets", "index-123.js"), "console.log('built');");
    fs.mkdirSync(path.join(tmpBase, "node_modules", "pkg"), { recursive: true });
    fs.writeFileSync(path.join(tmpBase, "node_modules", "pkg", "index.js"), "module.exports = 1;");
    fs.mkdirSync(path.join(tmpBase, ".vite", "deps"), { recursive: true });
    fs.writeFileSync(path.join(tmpBase, ".vite", "deps", "react.js"), "// cache");
    fs.mkdirSync(path.join(tmpBase, ".cache"), { recursive: true });
    fs.writeFileSync(path.join(tmpBase, ".cache", "state.json"), "{}");
    fs.mkdirSync(path.join(tmpBase, "tests"), { recursive: true });
    fs.writeFileSync(path.join(tmpBase, "tests", "unit.test.ts"), "// test change");
    fs.writeFileSync(path.join(tmpBase, ".env"), "GEMINI_API_KEY=secret");
    fs.writeFileSync(path.join(tmpBase, ".env.local"), "PORT=3000");
    fs.writeFileSync(path.join(tmpBase, "server.log"), "boot log");
    fs.writeFileSync(path.join(tmpBase, "src", "draft.tmp"), "temp");
    fs.writeFileSync(path.join(tmpBase, ".DS_Store"), "mac");
    fs.writeFileSync(path.join(tmpBase, "tsconfig.tsbuildinfo"), "{}");
    fs.writeFileSync(path.join(tmpBase, "vite.config.ts.timestamp-12345.mjs"), "// vite temp");

    assert.equal(computeBuildFingerprint(tmpBase), baselineId);

    // Editing a relevant source file must change the fingerprint
    fs.writeFileSync(
      path.join(tmpBase, "src", "App.tsx"),
      "export default function App() { return 'updated'; }\n",
    );
    const afterSourceEdit = computeBuildFingerprint(tmpBase);
    assert.notEqual(afterSourceEdit, baselineId);

    // Renaming a source file without changing contents must also change the fingerprint
    fs.renameSync(
      path.join(tmpBase, "src", "App.tsx"),
      path.join(tmpBase, "src", "MainApp.tsx"),
    );
    const afterRename = computeBuildFingerprint(tmpBase);
    assert.notEqual(afterRename, afterSourceEdit);
  } finally {
    fs.rmSync(tmpBase, { recursive: true, force: true });
  }
});

test("17. Fresh development Vite bundle matches /api/health serverBootId", async () => {
  const app = createApiApp();
  const vite = await createViteServer({
    server: { middlewareMode: true, hmr: false },
    appType: "spa",
  });
  app.use(vite.middlewares);

  const server = await new Promise<ReturnType<typeof app.listen>>((resolve) => {
    const s = app.listen(0, "127.0.0.1", () => resolve(s));
  });

  try {
    const { port } = server.address() as AddressInfo;
    const baseUrl = `http://127.0.0.1:${port}`;

    const healthRes = await fetch(`${baseUrl}/api/health`);
    assert.equal(healthRes.status, 200);
    const health = (await healthRes.json()) as {
      ok: boolean;
      serverBootId: string;
      startedAt: string;
      mode: string;
    };
    assert.equal(health.ok, true);
    assert.equal(health.serverBootId, SERVER_BOOT_ID);

    const htmlRes = await fetch(`${baseUrl}/`);
    assert.equal(htmlRes.status, 200);
    const htmlText = await htmlRes.text();
    assert.ok(
      htmlText.includes("/@vite/client"),
      "Dev HTML entry must include Vite client loader that imports /@vite/env",
    );

    const envRes = await fetch(`${baseUrl}/@vite/env`);
    assert.equal(envRes.status, 200);
    const envText = await envRes.text();
    const match = envText.match(/"__NEUROTALK_BUNDLE_ID__":\s*"([0-9a-f]{64})"/);
    assert.ok(
      match,
      "Vite /@vite/env must define __NEUROTALK_BUNDLE_ID__ as a 64-char SHA-256 hex string",
    );
    assert.equal(match[1], health.serverBootId);
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
    await vite.close();
  }
});

test("18. Production Vite build embeds the same build ID as the production server even after dist/ is written", async () => {
  const tmpOutDir = fs.mkdtempSync(path.join(os.tmpdir(), "neurotalk-prod-dist-"));
  try {
    await viteBuild({
      logLevel: "silent",
      build: {
        outDir: tmpOutDir,
        emptyOutDir: true,
      },
    });

    const assetsDir = path.join(tmpOutDir, "assets");
    const jsFiles = fs
      .readdirSync(assetsDir)
      .filter((file) => file.endsWith(".js"));
    assert.ok(jsFiles.length > 0, "Expected production JS bundle in assets/");

    const bundleContents = jsFiles
      .map((file) => fs.readFileSync(path.join(assetsDir, file), "utf8"))
      .join("\n");

    assert.ok(
      bundleContents.includes(SERVER_BOOT_ID),
      "Production JS bundle must contain the exact deterministic SERVER_BOOT_ID",
    );

    // Simulate separate production Node server startup after dist/ exists
    const prodServerBootId = execFileSync(
      process.execPath,
      [
        "--input-type=module",
        "-e",
        "import('./server/versionInfo.ts').then(m => process.stdout.write(m.SERVER_BOOT_ID))",
      ],
      {
        encoding: "utf8",
        env: { ...process.env, NODE_ENV: "production" },
      },
    );
    assert.equal(prodServerBootId, SERVER_BOOT_ID);
  } finally {
    fs.rmSync(tmpOutDir, { recursive: true, force: true });
  }
});

test("19. Stale client bundle detection remains active when clientBundleId differs from serverBootId", () => {
  const appSource = fs.readFileSync(
    path.resolve(process.cwd(), "src/App.tsx"),
    "utf8",
  );
  assert.match(
    appSource,
    /\[NeuroTalk version\] Preview bundle differs from running server/,
  );
  assert.match(
    appSource,
    /data\.serverBootId === clientBundleId/,
  );

  // Simulate an older client bundle talking to a newer server build
  const staleClientBundleId = "0".repeat(64);
  const currentServerBootId = SERVER_BOOT_ID;
  assert.notEqual(staleClientBundleId, currentServerBootId);
  const versionMatch =
    Boolean(currentServerBootId) && currentServerBootId === staleClientBundleId;
  assert.equal(versionMatch, false);
});


