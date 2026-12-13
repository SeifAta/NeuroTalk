import test from "node:test";
import assert from "node:assert/strict";
import type { AddressInfo } from "node:net";
import { ThinkingLevel } from "@google/genai";
import { createApiApp } from "../server.ts";
import {
  buildGeminiRequestConfig,
  FALLBACK_GEMINI_MODEL,
  formatConversationForPrompt,
  GEMINI_MODEL,
  generateContextSuggestions,
  mapProviderException,
  MIN_RETRY_REMAINING_MS,
  parseAndNormalizeGeminiSuggestionText,
  PER_ATTEMPT_TIMEOUT_MS,
  RETRY_BACKOFF_MS,
  selectTurnsForPrompt,
  SuggestionServiceError,
  TOTAL_SUGGESTION_BUDGET_MS,
} from "../server/suggestionService.ts";
import type {
  ConversationContextSummary,
  ConversationTurn,
  SuggestionApiResponse,
  SuggestionRequestPayload,
} from "../src/types/suggestions.ts";
import {
  assessResponseOpportunity,
  buildHistoryForSuggestionRequest,
  inspectUtteranceForEvaluation,
} from "../src/utils/transcriptProcessing.ts";

function makeTurn(
  index: number,
  text: string,
  role: "speaker" | "user" = "speaker",
): ConversationTurn {
  return {
    turnKey: `${role}-${index}`,
    role,
    text,
    timestamp: `12:00:${String(index).padStart(2, "0")}`,
    isFinal: true,
  };
}

function makeReadyApiResponse(turnKey: string): SuggestionApiResponse {
  return {
    opportunity: {
      shouldSuggest: true,
      reason: "Speaker asked a direct question.",
    },
    context: {
      currentTopic: "Daily check-in",
      summaryLine: "Speaker asked a question.",
      discussionPoints: ["Speaker asked a question."],
    },
    suggestions: [
      { id: `${turnKey}:cand:1`, rank: 1, text: "Yes, it went well.", intentLabel: "Confirm", relevanceScore: 0.9 },
      { id: `${turnKey}:cand:2`, rank: 2, text: "It was okay, a bit busy.", intentLabel: "Qualify", relevanceScore: 0.85 },
      { id: `${turnKey}:cand:3`, rank: 3, text: "Pretty good, how about yours?", intentLabel: "Reciprocate", relevanceScore: 0.8 },
    ],
  };
}

function makeSamplePayload(text = "Did you enjoy your time?"): SuggestionRequestPayload {
  const turn = makeTurn(1, text);
  return {
    history: [turn],
    latestFinalUtterance: turn,
  };
}

// ---------------------------------------------------------------------------
// 1. Cancellation tests
// ---------------------------------------------------------------------------

test("C.1.1 Client disconnect aborts server-side Gemini generation signal", async () => {
  const originalKey = process.env.GEMINI_API_KEY;
  process.env.GEMINI_API_KEY = "test-gemini-key";

  let receivedSignal: AbortSignal | undefined;
  let abortedPromiseResolved = false;

  const app = createApiApp({
    suggestionGenerator: async (_apiKey, payload, options) => {
      receivedSignal = options?.signal;
      return await new Promise<SuggestionApiResponse>((resolve, reject) => {
        const timer = setTimeout(() => {
          resolve(makeReadyApiResponse(payload.latestFinalUtterance.turnKey));
        }, 5000);

        options?.signal?.addEventListener(
          "abort",
          () => {
            clearTimeout(timer);
            abortedPromiseResolved = true;
            reject(
              new SuggestionServiceError(
                "GEMINI_REQUEST_CANCELLED",
                499,
                "The suggestion request was cancelled.",
              ),
            );
          },
          { once: true },
        );
      });
    },
  });

  const server = await new Promise<ReturnType<typeof app.listen>>((resolve) => {
    const s = app.listen(0, "127.0.0.1", () => resolve(s));
  });

  try {
    const { port } = server.address() as AddressInfo;
    const clientAbort = new AbortController();
    setTimeout(() => clientAbort.abort(), 40);

    await assert.rejects(
      () =>
        fetch(`http://127.0.0.1:${port}/api/suggestions`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(makeSamplePayload()),
          signal: clientAbort.signal,
        }),
      (err: unknown) => (err as { name?: string })?.name === "AbortError",
    );

    // Allow close event propagation on server socket
    await new Promise((r) => setTimeout(r, 60));

    assert.ok(receivedSignal, "suggestionGenerator must receive an AbortSignal");
    assert.equal(receivedSignal.aborted, true, "Server signal must abort on client disconnect");
    assert.equal(abortedPromiseResolved, true, "In-flight Gemini operation must abort on disconnect");
  } finally {
    await new Promise<void>((resolve) => {
      server.close(() => resolve());
      server.closeAllConnections?.();
    });
    if (originalKey === undefined) delete process.env.GEMINI_API_KEY;
    else process.env.GEMINI_API_KEY = originalKey;
  }
});

test("C.1.2 Internal attempt timeout aborts the underlying Gemini operation signal", async () => {
  let attemptSignal: AbortSignal | undefined;
  let observedAbort = false;

  await assert.rejects(
    () =>
      generateContextSuggestions("dummy-key", makeSamplePayload(), {
        totalBudgetMs: 400,
        perAttemptTimeoutMs: 60,
        minRetryRemainingMs: 100,
        retryBackoffMs: 10,
        invokeAttempt: async (_payload, _timeoutMs, signal) => {
          attemptSignal = signal;
          return await new Promise<SuggestionApiResponse>((_resolve, reject) => {
            signal.addEventListener(
              "abort",
              () => {
                observedAbort = true;
                reject(new DOMException("Aborted", "AbortError"));
              },
              { once: true },
            );
          });
        },
      }),
    (err: unknown) =>
      err instanceof SuggestionServiceError && err.code === "GEMINI_TIMEOUT",
  );

  assert.ok(attemptSignal);
  assert.equal(attemptSignal.aborted, true);
  assert.equal(observedAbort, true);
});

test("C.1.3 Cancelled requests do not retry even on transient failures or during backoff", async () => {
  // Case A: caller aborts while attempt 1 is in flight and rejects with 503
  const controllerA = new AbortController();
  let callsA = 0;

  await assert.rejects(
    () =>
      generateContextSuggestions("dummy-key", makeSamplePayload(), {
        signal: controllerA.signal,
        totalBudgetMs: 10000,
        perAttemptTimeoutMs: 5000,
        minRetryRemainingMs: 1000,
        retryBackoffMs: 25,
        invokeAttempt: async (_payload, _timeoutMs, signal) => {
          callsA += 1;
          controllerA.abort();
          assert.equal(signal.aborted, true);
          throw { status: 503, message: "UNAVAILABLE" };
        },
      }),
    (err: unknown) =>
      err instanceof SuggestionServiceError &&
      err.code === "GEMINI_REQUEST_CANCELLED",
  );
  assert.equal(callsA, 1, "Aborted request must never trigger a retry");

  // Case B: caller aborts during retry backoff sleep after a fast 503
  const controllerB = new AbortController();
  let callsB = 0;
  setTimeout(() => controllerB.abort(), 35);

  await assert.rejects(
    () =>
      generateContextSuggestions("dummy-key", makeSamplePayload(), {
        signal: controllerB.signal,
        totalBudgetMs: 10000,
        perAttemptTimeoutMs: 5000,
        minRetryRemainingMs: 1000,
        retryBackoffMs: 200,
        invokeAttempt: async () => {
          callsB += 1;
          throw new SuggestionServiceError("GEMINI_SERVICE_UNAVAILABLE", 503, "Busy");
        },
      }),
    (err: unknown) =>
      err instanceof SuggestionServiceError &&
      err.code === "GEMINI_REQUEST_CANCELLED",
  );
  assert.equal(callsB, 1, "Request cancelled during backoff must not start attempt 2");
});

test("C.1.4 Completed requests are not accidentally aborted after body read or response finish", async () => {
  const originalKey = process.env.GEMINI_API_KEY;
  process.env.GEMINI_API_KEY = "test-gemini-key";

  let observedSignal: AbortSignal | undefined;
  let abortedDuringRun = false;

  const app = createApiApp({
    suggestionGenerator: async (_apiKey, payload, options) => {
      observedSignal = options?.signal;
      options?.signal?.addEventListener("abort", () => {
        abortedDuringRun = true;
      });
      // Wait long enough that express.json() req 'close' has already fired
      await new Promise((r) => setTimeout(r, 50));
      return makeReadyApiResponse(payload.latestFinalUtterance.turnKey);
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
      body: JSON.stringify(makeSamplePayload()),
    });

    assert.equal(res.status, 200);
    const body = (await res.json()) as SuggestionApiResponse;
    assert.equal(body.suggestions.length, 3);

    await new Promise((r) => setTimeout(r, 30));
    assert.ok(observedSignal);
    assert.equal(abortedDuringRun, false);
    assert.equal(observedSignal.aborted, false);
  } finally {
    await new Promise<void>((resolve) => {
      server.close(() => resolve());
      server.closeAllConnections?.();
    });
    if (originalKey === undefined) delete process.env.GEMINI_API_KEY;
    else process.env.GEMINI_API_KEY = originalKey;
  }
});

test("C.1.5 Multiple concurrent requests maintain independent cancellation signals", async () => {
  const originalKey = process.env.GEMINI_API_KEY;
  process.env.GEMINI_API_KEY = "test-gemini-key";

  const signalsByTurn = new Map<string, AbortSignal>();

  const app = createApiApp({
    suggestionGenerator: async (_apiKey, payload, options) => {
      const turnKey = payload.latestFinalUtterance.turnKey;
      if (options?.signal) {
        signalsByTurn.set(turnKey, options.signal);
      }

      return await new Promise<SuggestionApiResponse>((resolve, reject) => {
        const delay = turnKey === "req-a" ? 400 : 120;
        const timer = setTimeout(() => {
          resolve(makeReadyApiResponse(turnKey));
        }, delay);

        options?.signal?.addEventListener(
          "abort",
          () => {
            clearTimeout(timer);
            reject(
              new SuggestionServiceError(
                "GEMINI_REQUEST_CANCELLED",
                499,
                "Cancelled",
              ),
            );
          },
          { once: true },
        );
      });
    },
  });

  const server = await new Promise<ReturnType<typeof app.listen>>((resolve) => {
    const s = app.listen(0, "127.0.0.1", () => resolve(s));
  });

  try {
    const { port } = server.address() as AddressInfo;
    const abortA = new AbortController();
    setTimeout(() => abortA.abort(), 30);

    const payloadA: SuggestionRequestPayload = {
      history: [],
      latestFinalUtterance: { ...makeTurn(1, "First request?"), turnKey: "req-a" },
    };
    const payloadB: SuggestionRequestPayload = {
      history: [],
      latestFinalUtterance: { ...makeTurn(2, "Second request?"), turnKey: "req-b" },
    };

    const [resA, resB] = await Promise.allSettled([
      fetch(`http://127.0.0.1:${port}/api/suggestions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payloadA),
        signal: abortA.signal,
      }),
      fetch(`http://127.0.0.1:${port}/api/suggestions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payloadB),
      }),
    ]);

    assert.equal(resA.status, "rejected");
    assert.equal(resB.status, "fulfilled");
    assert.equal(resB.value.status, 200);
    assert.equal(signalsByTurn.get("req-a")?.aborted, true);
    assert.equal(signalsByTurn.get("req-b")?.aborted, false);
  } finally {
    await new Promise<void>((resolve) => {
      server.close(() => resolve());
      server.closeAllConnections?.();
    });
    if (originalKey === undefined) delete process.env.GEMINI_API_KEY;
    else process.env.GEMINI_API_KEY = originalKey;
  }
});

// ---------------------------------------------------------------------------
// 2. Timeout allocation tests
// ---------------------------------------------------------------------------

test("C.2.1 Timeout constants match 20s / 10s / 3s / 250ms budget", () => {
  assert.equal(TOTAL_SUGGESTION_BUDGET_MS, 20000);
  assert.equal(PER_ATTEMPT_TIMEOUT_MS, 10000);
  assert.equal(MIN_RETRY_REMAINING_MS, 3000);
  assert.equal(RETRY_BACKOFF_MS, 250);
});

test("C.2.2 First attempt succeeds with 10s timeout allocation", async () => {
  let seenTimeout = 0;
  let attempts = 0;

  const result = await generateContextSuggestions("dummy-key", makeSamplePayload(), {
    invokeAttempt: async (payload, attemptTimeoutMs) => {
      attempts += 1;
      seenTimeout = attemptTimeoutMs;
      return makeReadyApiResponse(payload.latestFinalUtterance.turnKey);
    },
  });

  assert.equal(attempts, 1);
  assert.equal(seenTimeout, 10000);
  assert.equal(result.suggestions.length, 3);
});

test("C.2.3 Fast transient 503 retries after backoff when remaining budget >= MIN_RETRY_REMAINING_MS", async () => {
  let attempts = 0;
  const timestamps: number[] = [];

  const result = await generateContextSuggestions("dummy-key", makeSamplePayload(), {
    totalBudgetMs: 12000,
    perAttemptTimeoutMs: 8500,
    minRetryRemainingMs: 3000,
    retryBackoffMs: 60,
    invokeAttempt: async (payload) => {
      attempts += 1;
      timestamps.push(Date.now());
      if (attempts === 1) {
        throw new SuggestionServiceError("GEMINI_SERVICE_UNAVAILABLE", 503, "Busy");
      }
      return makeReadyApiResponse(payload.latestFinalUtterance.turnKey);
    },
  });

  assert.equal(attempts, 2);
  assert.equal(result.suggestions.length, 3);
  assert.ok(timestamps[1] - timestamps[0] >= 50, "Retry must wait backoff before attempt 2");
});

test("C.2.4 Insufficient remaining budget prevents retry while Attempt 1 timeout falls back when budget allows", async () => {
  // Case A: fast failure, but remainingAfterAttempt - retryBackoffMs < minRetryRemainingMs
  let callsA = 0;
  await assert.rejects(
    () =>
      generateContextSuggestions("dummy-key", makeSamplePayload(), {
        totalBudgetMs: 320,
        perAttemptTimeoutMs: 250,
        minRetryRemainingMs: 260,
        retryBackoffMs: 50,
        invokeAttempt: async () => {
          callsA += 1;
          await new Promise((r) => setTimeout(r, 30));
          // Remaining ~290ms, minus 50ms backoff = 240ms < 260ms
          throw new SuggestionServiceError("GEMINI_SERVICE_UNAVAILABLE", 503, "Busy");
        },
      }),
    (err: unknown) =>
      err instanceof SuggestionServiceError &&
      err.code === "GEMINI_SERVICE_UNAVAILABLE",
  );
  assert.equal(callsA, 1, "Must not retry when remaining budget minus backoff is below minRetryRemainingMs");

  // Case B: Attempt 1 timeout falls back to FALLBACK_GEMINI_MODEL when sufficient budget remains
  const modelsTried: string[] = [];
  const recovered = await generateContextSuggestions("dummy-key", makeSamplePayload(), {
    totalBudgetMs: 1000,
    perAttemptTimeoutMs: 60,
    minRetryRemainingMs: 100,
    retryBackoffMs: 10,
    invokeAttempt: async (payload, _timeoutMs, _signal, model) => {
      modelsTried.push(model);
      if (modelsTried.length === 1) {
        await new Promise((r) => setTimeout(r, 80));
        throw new SuggestionServiceError("GEMINI_SERVICE_UNAVAILABLE", 503, "Busy");
      }
      return makeReadyApiResponse(payload.latestFinalUtterance.turnKey);
    },
  });
  assert.deepEqual(modelsTried, [GEMINI_MODEL, FALLBACK_GEMINI_MODEL]);
  assert.equal(recovered.suggestions.length, 3);

  // Case C: Attempt 1 timeout does NOT retry when remaining budget is below minRetryRemainingMs
  let callsC = 0;
  await assert.rejects(
    () =>
      generateContextSuggestions("dummy-key", makeSamplePayload(), {
        totalBudgetMs: 120,
        perAttemptTimeoutMs: 60,
        minRetryRemainingMs: 100,
        retryBackoffMs: 10,
        invokeAttempt: async () => {
          callsC += 1;
          await new Promise((r) => setTimeout(r, 80));
          throw new SuggestionServiceError("GEMINI_SERVICE_UNAVAILABLE", 503, "Busy");
        },
      }),
    (err: unknown) =>
      err instanceof SuggestionServiceError && err.code === "GEMINI_TIMEOUT",
  );
  assert.equal(callsC, 1, "Attempt timeout with insufficient remaining budget must not retry");
});

test("C.2.5 Total request duration stays bounded by totalBudgetMs across retry", async () => {
  const budgetMs = 450;
  const startedAt = Date.now();
  let attempts = 0;

  await assert.rejects(
    () =>
      generateContextSuggestions("dummy-key", makeSamplePayload(), {
        totalBudgetMs: budgetMs,
        perAttemptTimeoutMs: 350,
        minRetryRemainingMs: 120,
        retryBackoffMs: 30,
        invokeAttempt: async (_payload, _timeoutMs, signal) => {
          attempts += 1;
          if (attempts === 1) {
            await new Promise((r) => setTimeout(r, 40));
            throw new SuggestionServiceError("GEMINI_SERVICE_UNAVAILABLE", 503, "Busy");
          }
          // Attempt 2 hangs until bounded timeout aborts it at totalBudgetMs
          return await new Promise<SuggestionApiResponse>((_resolve, reject) => {
            signal.addEventListener(
              "abort",
              () => reject(new DOMException("Aborted", "AbortError")),
              { once: true },
            );
          });
        },
      }),
    (err: unknown) =>
      err instanceof SuggestionServiceError && err.code === "GEMINI_TIMEOUT",
  );

  const elapsedMs = Date.now() - startedAt;
  assert.equal(attempts, 2);
  assert.ok(
    elapsedMs <= budgetMs + 100,
    `Expected total duration <= ${budgetMs + 100}ms, got ${elapsedMs}ms`,
  );
});

// ---------------------------------------------------------------------------
// 3. Context window & prompt deduplication tests
// ---------------------------------------------------------------------------

test("C.3.1 Retains 8 recent turns when summary exists and 14 turns when no summary exists", () => {
  const turns18: ConversationTurn[] = Array.from({ length: 18 }, (_, i) =>
    makeTurn(i + 1, `Utterance number ${i + 1}`, i % 4 === 3 ? "user" : "speaker"),
  );
  const emptySignatures = new Map<string, string>();

  const withSummary = buildHistoryForSuggestionRequest(turns18, emptySignatures, {
    hasContextSummary: true,
  });
  assert.equal(withSummary.length, 8);
  assert.deepEqual(
    withSummary.map((t) => t.turnKey),
    turns18.slice(-8).map((t) => t.turnKey),
  );

  const withoutSummary = buildHistoryForSuggestionRequest(
    turns18,
    new Map(turns18.slice(0, 4).map((t) => [t.turnKey, t.text])),
    { hasContextSummary: false },
  );
  assert.equal(withoutSummary.length, 14);
  assert.deepEqual(
    withoutSummary.map((t) => t.turnKey),
    turns18.slice(-14).map((t) => t.turnKey),
  );

  // Server-side prompt selection also respects 8 vs 14 turns
  const latest = turns18[turns18.length - 1];
  assert.equal(selectTurnsForPrompt(turns18, latest, true).length, 8);
  assert.equal(selectTurnsForPrompt(turns18, latest, false).length, 14);
});

test("C.3.2 Prompt avoids duplicating summary points & latest utterance while preserving chronology", () => {
  const turns: ConversationTurn[] = [
    makeTurn(1, "We talked about breakfast earlier."),
    makeTurn(2, "Yeah."),
    makeTurn(3, "Coffee, please.", "user"),
    makeTurn(4, "Do you want to sit outside?"),
  ];
  const summary: ConversationContextSummary = {
    currentTopic: "Breakfast and coffee",
    summaryLine: "Speaker asked about seating after ordering coffee.",
    discussionPoints: [
      "Earlier planning about weekend schedule",
      'Speaker noted: "Yeah."',
      'User confirmed: "Coffee, please."',
    ],
  };

  const promptText = formatConversationForPrompt(
    turns,
    turns[3],
    undefined,
    summary,
  );

  // Older non-duplicate point kept; turns already in raw 8-turn window not echoed as summary points
  assert.match(promptText, /Earlier planning about weekend schedule/);
  assert.doesNotMatch(promptText, /Speaker noted: "Yeah\."/);
  assert.doesNotMatch(promptText, /User confirmed: "Coffee, please\."/);

  // Latest utterance appears exactly once in the formatted prompt
  const matches = promptText.match(/Do you want to sit outside\?/g) ?? [];
  assert.equal(matches.length, 1);

  // Chronology preserved oldest -> newest
  const idx1 = promptText.indexOf("We talked about breakfast earlier.");
  const idx2 = promptText.indexOf("Yeah.");
  const idx3 = promptText.indexOf("Coffee, please.");
  const idx4 = promptText.indexOf("Do you want to sit outside?");
  assert.ok(idx1 < idx2 && idx2 < idx3 && idx3 < idx4);
});

// ---------------------------------------------------------------------------
// 4. Local acknowledgment filtering tests
// ---------------------------------------------------------------------------

test("C.4.1 Contractions tokenize as single lexical units", () => {
  const inspected = inspectUtteranceForEvaluation("Yeah, I'm fine.");
  assert.deepEqual(inspected.contentWords, ["yeah", "i'm", "fine"]);
  assert.equal(inspected.isRoutineStatusReply, true);
});

test("C.4.2 Routine acknowledgments filter locally without open prompt, while questions and stories remain eligible", () => {
  // "Yeah, I'm fine." -> no opportunity
  const yeahFine = assessResponseOpportunity(makeTurn(1, "Yeah, I'm fine."), []);
  assert.equal(yeahFine.shouldEvaluate, false);

  // "I'm fine." -> no opportunity
  const imFine = assessResponseOpportunity(makeTurn(2, "I'm fine."), []);
  assert.equal(imFine.shouldEvaluate, false);

  // "Doing good." and "Sounds good." -> no opportunity without open prompt
  assert.equal(
    assessResponseOpportunity(makeTurn(3, "Doing good."), []).shouldEvaluate,
    false,
  );
  assert.equal(
    assessResponseOpportunity(makeTurn(4, "Sounds good."), []).shouldEvaluate,
    false,
  );
  // Question mark on "Sounds good?" still prompts evaluation
  assert.equal(
    assessResponseOpportunity(makeTurn(5, "Sounds good?"), []).shouldEvaluate,
    true,
  );

  // "Not bad." -> no opportunity in an ordinary greeting exchange
  assert.equal(
    assessResponseOpportunity(makeTurn(6, "Not bad."), [
      makeTurn(5, "How are you?"),
    ]).shouldEvaluate,
    false,
  );
  assert.equal(
    assessResponseOpportunity(makeTurn(7, "Not bad."), [
      makeTurn(6, "Hey, good morning."),
    ]).shouldEvaluate,
    false,
  );

  // "I'm fine, how are you?" -> evaluation retained
  const fineHowAreYou = assessResponseOpportunity(
    makeTurn(8, "I'm fine, how are you?"),
    [],
  );
  assert.equal(fineHowAreYou.shouldEvaluate, true);

  // Substantive personal story -> evaluation retained
  const story = assessResponseOpportunity(
    makeTurn(9, "So last week I went to my sister and we had breakfast."),
    [],
  );
  assert.equal(story.shouldEvaluate, true);

  const storyAfterAck = assessResponseOpportunity(
    makeTurn(10, "Yeah, I'm fine, I actually went to the clinic this morning."),
    [],
  );
  assert.equal(storyAfterAck.shouldEvaluate, true);

  // New question -> evaluation retained
  const newQuestion = assessResponseOpportunity(
    makeTurn(11, "What did you do today?"),
    [makeTurn(10, "Yeah, I'm fine.")],
  );
  assert.equal(newQuestion.shouldEvaluate, true);
});

test("C.4.3 Composite greeting inquiries suppress trailing status replies without suppressing reciprocal or substantive questions", () => {
  // Composite greeting examples -> trailing routine status reply stays local
  assert.equal(
    assessResponseOpportunity(makeTurn(4, "Not bad."), [
      makeTurn(1, "How are you?"),
      makeTurn(2, "Yeah, I'm fine."),
      makeTurn(3, "I'm fine. How are you?"),
    ]).shouldEvaluate,
    false,
  );

  assert.equal(
    assessResponseOpportunity(makeTurn(2, "I'm okay."), [
      makeTurn(1, "Good, how about you?"),
    ]).shouldEvaluate,
    false,
  );

  assert.equal(
    assessResponseOpportunity(makeTurn(2, "Pretty good."), [
      makeTurn(1, "Doing well. How are you?"),
    ]).shouldEvaluate,
    false,
  );

  // Existing behavior: "How are you?" -> "Yeah, I'm fine." stays local
  assert.equal(
    assessResponseOpportunity(makeTurn(2, "Yeah, I'm fine."), [
      makeTurn(1, "How are you?"),
    ]).shouldEvaluate,
    false,
  );

  // Reciprocal question turns themselves must still trigger evaluation
  assert.equal(
    assessResponseOpportunity(makeTurn(3, "I'm fine, how are you?"), [
      makeTurn(1, "How are you?"),
    ]).shouldEvaluate,
    true,
  );
  assert.equal(
    assessResponseOpportunity(makeTurn(1, "Good, how about you?"), [])
      .shouldEvaluate,
    true,
  );

  // Substantive questions containing "how are you" / "how about you" must NOT be classified as greetings
  assert.equal(
    assessResponseOpportunity(makeTurn(2, "Not bad."), [
      makeTurn(1, "How are you feeling after the surgery?"),
    ]).shouldEvaluate,
    true,
  );
  assert.equal(
    assessResponseOpportunity(makeTurn(2, "Not bad."), [
      makeTurn(1, "I went to the hospital earlier, how are you?"),
    ]).shouldEvaluate,
    true,
  );
  assert.equal(
    assessResponseOpportunity(makeTurn(2, "I'm okay."), [
      makeTurn(1, "We should leave at five, how about you?"),
    ]).shouldEvaluate,
    true,
  );
});

test("C.5.1 Error classification precedence: 404 is GEMINI_MODEL_NOT_FOUND, 503 with 'timeout' stays GEMINI_SERVICE_UNAVAILABLE, and 429 stays GEMINI_RATE_LIMITED", () => {
  assert.equal(GEMINI_MODEL, "gemini-3.5-flash-lite");
  assert.equal(FALLBACK_GEMINI_MODEL, "gemini-4-hydrogen");

  const notFound = mapProviderException({
    name: "ApiError",
    status: 404,
    message: 'got status: 404 NOT_FOUND. {"error":{"code":404,"message":"models/bad-model is not found","status":"NOT_FOUND"}}',
  });
  assert.equal(notFound.code, "GEMINI_MODEL_NOT_FOUND");
  assert.equal(notFound.status, 404);

  const unavailableWithTimeoutWord = mapProviderException({
    name: "ApiError",
    status: 503,
    message: '{"error":{"code":503,"message":"Upstream timeout while scheduling","status":"UNAVAILABLE"}}',
  });
  assert.equal(unavailableWithTimeoutWord.code, "GEMINI_SERVICE_UNAVAILABLE");
  assert.equal(unavailableWithTimeoutWord.status, 503);

  const server500 = mapProviderException({ name: "ApiError", status: 500, message: "INTERNAL" });
  assert.equal(server500.code, "GEMINI_SERVICE_UNAVAILABLE");

  const server502 = mapProviderException({ name: "ApiError", status: 502, message: "BAD_GATEWAY" });
  assert.equal(server502.code, "GEMINI_SERVICE_UNAVAILABLE");

  const timeout504 = mapProviderException({ name: "ApiError", status: 504, message: "DEADLINE_EXCEEDED" });
  assert.equal(timeout504.code, "GEMINI_TIMEOUT");

  const rateLimit429 = mapProviderException({
    name: "ApiError",
    status: 429,
    message: '{"error":{"code":429,"message":"Quota exceeded","status":"RESOURCE_EXHAUSTED"}}',
  });
  assert.equal(rateLimit429.code, "GEMINI_RATE_LIMITED");
  assert.equal(rateLimit429.status, 429);
});

test("C.5.2 Request config construction sets schema and ThinkingLevel.LOW only on fallback model", () => {
  const controller = new AbortController();
  const payload = makeSamplePayload("Did you enjoy your time?");

  const primaryCfg = buildGeminiRequestConfig(payload, GEMINI_MODEL, controller.signal);
  assert.equal(primaryCfg.model, "gemini-3.5-flash-lite");
  assert.equal(primaryCfg.config.responseMimeType, "application/json");
  assert.ok(primaryCfg.config.responseSchema);
  assert.match(primaryCfg.config.systemInstruction, /NeuroTalk/);
  assert.equal(primaryCfg.config.abortSignal, controller.signal);
  assert.equal("thinkingConfig" in primaryCfg.config, false);

  const fallbackCfg = buildGeminiRequestConfig(payload, FALLBACK_GEMINI_MODEL, controller.signal);
  assert.equal(fallbackCfg.model, "gemini-4-hydrogen");
  assert.equal(fallbackCfg.config.responseMimeType, "application/json");
  assert.equal(fallbackCfg.config.responseSchema, primaryCfg.config.responseSchema);
  assert.equal(fallbackCfg.config.systemInstruction, primaryCfg.config.systemInstruction);
  assert.equal(fallbackCfg.config.abortSignal, controller.signal);
  assert.deepEqual(
    (fallbackCfg.config as { thinkingConfig?: { thinkingLevel: ThinkingLevel } }).thinkingConfig,
    { thinkingLevel: ThinkingLevel.LOW },
  );
});

test("C.5.3 Primary 503 -> fallback success, and primary 503 -> fallback 503", async () => {
  const modelsSuccess: string[] = [];
  const recovered = await generateContextSuggestions("dummy-key", makeSamplePayload(), {
    retryBackoffMs: 10,
    invokeAttempt: async (payload, _timeoutMs, _signal, model) => {
      modelsSuccess.push(model);
      if (modelsSuccess.length === 1) {
        const err = new Error('{"error":{"code":503,"message":"High demand","status":"UNAVAILABLE"}}') as Error & {
          status: number;
        };
        err.name = "ApiError";
        err.status = 503;
        throw err;
      }
      return makeReadyApiResponse(payload.latestFinalUtterance.turnKey);
    },
  });
  assert.deepEqual(modelsSuccess, [GEMINI_MODEL, FALLBACK_GEMINI_MODEL]);
  assert.equal(recovered.suggestions.length, 3);

  const modelsBothFail: string[] = [];
  await assert.rejects(
    () =>
      generateContextSuggestions("dummy-key", makeSamplePayload(), {
        retryBackoffMs: 10,
        invokeAttempt: async (_payload, _timeoutMs, _signal, model) => {
          modelsBothFail.push(model);
          const err = new Error('{"error":{"code":503,"message":"Still unavailable","status":"UNAVAILABLE"}}') as Error & {
            status: number;
          };
          err.name = "ApiError";
          err.status = 503;
          throw err;
        },
      }),
    (err: unknown) =>
      err instanceof SuggestionServiceError &&
      err.code === "GEMINI_SERVICE_UNAVAILABLE" &&
      err.status === 503,
  );
  assert.deepEqual(modelsBothFail, [GEMINI_MODEL, FALLBACK_GEMINI_MODEL]);
});

test("C.5.4 Primary 503 -> fallback timeout, and caller cancellation during fallback", async () => {
  const modelsTimeout: string[] = [];
  await assert.rejects(
    () =>
      generateContextSuggestions("dummy-key", makeSamplePayload(), {
        totalBudgetMs: 350,
        perAttemptTimeoutMs: 250,
        minRetryRemainingMs: 100,
        retryBackoffMs: 15,
        invokeAttempt: async (_payload, _timeoutMs, signal, model) => {
          modelsTimeout.push(model);
          if (modelsTimeout.length === 1) {
            const err = new Error("UNAVAILABLE") as Error & { status: number };
            err.name = "ApiError";
            err.status = 503;
            throw err;
          }
          return await new Promise<SuggestionApiResponse>((_resolve, reject) => {
            signal.addEventListener(
              "abort",
              () => reject(new DOMException("Aborted", "AbortError")),
              { once: true },
            );
          });
        },
      }),
    (err: unknown) =>
      err instanceof SuggestionServiceError && err.code === "GEMINI_TIMEOUT",
  );
  assert.deepEqual(modelsTimeout, [GEMINI_MODEL, FALLBACK_GEMINI_MODEL]);

  // Caller cancellation while attempt 2 (fallback) is actively in flight
  const callerController = new AbortController();
  const modelsCancel: string[] = [];
  let fallbackSignalAborted = false;

  await assert.rejects(
    () =>
      generateContextSuggestions("dummy-key", makeSamplePayload(), {
        signal: callerController.signal,
        totalBudgetMs: 5000,
        perAttemptTimeoutMs: 3000,
        minRetryRemainingMs: 1000,
        retryBackoffMs: 10,
        invokeAttempt: async (_payload, _timeoutMs, signal, model) => {
          modelsCancel.push(model);
          if (modelsCancel.length === 1) {
            const err = new Error("UNAVAILABLE") as Error & { status: number };
            err.name = "ApiError";
            err.status = 503;
            throw err;
          }
          setTimeout(() => callerController.abort(), 25);
          return await new Promise<SuggestionApiResponse>((_resolve, reject) => {
            signal.addEventListener(
              "abort",
              () => {
                fallbackSignalAborted = true;
                reject(new DOMException("Aborted", "AbortError"));
              },
              { once: true },
            );
          });
        },
      }),
    (err: unknown) =>
      err instanceof SuggestionServiceError &&
      err.code === "GEMINI_REQUEST_CANCELLED",
  );
  assert.deepEqual(modelsCancel, [GEMINI_MODEL, FALLBACK_GEMINI_MODEL]);
  assert.equal(fallbackSignalAborted, true);
});

test("C.5.5 Primary 429 and primary 404 do not trigger automatic fallback", async () => {
  const models429: string[] = [];
  await assert.rejects(
    () =>
      generateContextSuggestions("dummy-key", makeSamplePayload(), {
        retryBackoffMs: 10,
        invokeAttempt: async (_payload, _timeoutMs, _signal, model) => {
          models429.push(model);
          const err = new Error('{"error":{"code":429,"message":"Rate limit","status":"RESOURCE_EXHAUSTED"}}') as Error & {
            status: number;
          };
          err.name = "ApiError";
          err.status = 429;
          throw err;
        },
      }),
    (err: unknown) =>
      err instanceof SuggestionServiceError && err.code === "GEMINI_RATE_LIMITED",
  );
  assert.deepEqual(models429, [GEMINI_MODEL]);

  const models404: string[] = [];
  await assert.rejects(
    () =>
      generateContextSuggestions("dummy-key", makeSamplePayload(), {
        retryBackoffMs: 10,
        invokeAttempt: async (_payload, _timeoutMs, _signal, model) => {
          models404.push(model);
          const err = new Error('{"error":{"code":404,"message":"Model not found","status":"NOT_FOUND"}}') as Error & {
            status: number;
          };
          err.name = "ApiError";
          err.status = 404;
          throw err;
        },
      }),
    (err: unknown) =>
      err instanceof SuggestionServiceError &&
      err.code === "GEMINI_MODEL_NOT_FOUND" &&
      err.status === 404,
  );
  assert.deepEqual(models404, [GEMINI_MODEL]);
});

test("C.5.6 Malformed fallback JSON and fallback with fewer than 3 candidates surface validation errors", async () => {
  const modelsMalformed: string[] = [];
  await assert.rejects(
    () =>
      generateContextSuggestions("dummy-key", makeSamplePayload(), {
        retryBackoffMs: 10,
        invokeAttempt: async (payload, _timeoutMs, _signal, model) => {
          modelsMalformed.push(model);
          if (modelsMalformed.length === 1) {
            const err = new Error("UNAVAILABLE") as Error & { status: number };
            err.name = "ApiError";
            err.status = 503;
            throw err;
          }
          return parseAndNormalizeGeminiSuggestionText(
            "{not-valid-json",
            payload.latestFinalUtterance.turnKey,
          );
        },
      }),
    (err: unknown) =>
      err instanceof SuggestionServiceError &&
      err.code === "GEMINI_MALFORMED_RESPONSE",
  );
  assert.deepEqual(modelsMalformed, [GEMINI_MODEL, FALLBACK_GEMINI_MODEL]);

  const modelsIncomplete: string[] = [];
  await assert.rejects(
    () =>
      generateContextSuggestions("dummy-key", makeSamplePayload(), {
        retryBackoffMs: 10,
        invokeAttempt: async (payload, _timeoutMs, _signal, model) => {
          modelsIncomplete.push(model);
          if (modelsIncomplete.length === 1) {
            const err = new Error("UNAVAILABLE") as Error & { status: number };
            err.name = "ApiError";
            err.status = 503;
            throw err;
          }
          return parseAndNormalizeGeminiSuggestionText(
            JSON.stringify({
              opportunity: { shouldSuggest: true, reason: "Direct question." },
              context: {
                currentTopic: "Greeting",
                summaryLine: "Speaker asked a question.",
                discussionPoints: ["Greeting"],
              },
              candidates: [
                { text: "Yes, thanks!", intentLabel: "Confirm", relevanceScore: 0.9 },
                { text: "Doing well.", intentLabel: "Reply", relevanceScore: 0.8 },
              ],
            }),
            payload.latestFinalUtterance.turnKey,
          );
        },
      }),
    (err: unknown) =>
      err instanceof SuggestionServiceError &&
      err.code === "GEMINI_INCOMPLETE_CANDIDATES",
  );
  assert.deepEqual(modelsIncomplete, [GEMINI_MODEL, FALLBACK_GEMINI_MODEL]);
});

test("C.5.7 Structured recovery logging captures fallback metrics cleanly without errors or sensitive data", async () => {
  const infoLogs: unknown[][] = [];
  const warnLogs: unknown[][] = [];
  const errorLogs: unknown[][] = [];

  const origInfo = console.info;
  const origWarn = console.warn;
  const origError = console.error;
  console.info = (...args: unknown[]) => {
    infoLogs.push(args);
  };
  console.warn = (...args: unknown[]) => {
    warnLogs.push(args);
  };
  console.error = (...args: unknown[]) => {
    errorLogs.push(args);
  };

  try {
    const secretKey = "AIzaSyTestFakeSecretKey1234567890";
    const sensitiveTranscript = "PRIVATE_MEDICAL_CONFESSION_XYZ";
    const sensitiveSummary = "PRIVATE_SUMMARY_SECRET_ABC";

    const payload: SuggestionRequestPayload = {
      history: [makeTurn(1, sensitiveTranscript)],
      latestFinalUtterance: makeTurn(2, "How did the appointment go?"),
      previousContextSummary: {
        currentTopic: sensitiveSummary,
        summaryLine: sensitiveSummary,
        discussionPoints: [sensitiveSummary],
      },
    };

    let attemptCount = 0;
    await generateContextSuggestions(secretKey, payload, {
      retryBackoffMs: 15,
      invokeAttempt: async (reqPayload) => {
        attemptCount += 1;
        if (attemptCount === 1) {
          const err = new Error(
            `{"error":{"code":503,"message":"Busy with key=${secretKey}","status":"UNAVAILABLE"}}`,
          ) as Error & { status: number };
          err.name = "ApiError";
          err.status = 503;
          throw err;
        }
        await new Promise((r) => setTimeout(r, 15));
        return makeReadyApiResponse(reqPayload.latestFinalUtterance.turnKey);
      },
    });

    assert.equal(errorLogs.length, 0, "Recovered retry must not emit console.error");
    assert.equal(warnLogs.length, 1, "Attempt 1 retryable failure must log via console.warn");
    assert.equal(infoLogs.length, 1, "Recovered fallback must log structured outcome via console.info");

    const [tag, entry] = infoLogs[0] as [string, Record<string, unknown>];
    assert.equal(tag, "[suggestionService:fallback]");
    assert.equal(entry.primaryModel, GEMINI_MODEL);
    assert.equal(entry.primaryFailureCode, "GEMINI_SERVICE_UNAVAILABLE");
    assert.equal(entry.primaryFailureStatus, 503);
    assert.equal(entry.fallbackModel, FALLBACK_GEMINI_MODEL);
    assert.equal(entry.fallbackSucceeded, true);
    assert.equal(typeof entry.fallbackAttemptLatencyMs, "number");
    assert.ok((entry.fallbackAttemptLatencyMs as number) >= 0);
    assert.equal(typeof entry.totalRequestDurationMs, "number");
    assert.ok((entry.totalRequestDurationMs as number) >= 15);

    const serializedLogs = JSON.stringify({ infoLogs, warnLogs });
    assert.equal(serializedLogs.includes(secretKey), false, "API key must never appear in logs");
    assert.equal(serializedLogs.includes(sensitiveTranscript), false, "Transcript text must never appear in logs");
    assert.equal(serializedLogs.includes(sensitiveSummary), false, "Context summary must never appear in logs");

    // Failed fallback emits error-level fallback_outcome with failure fields
    infoLogs.length = 0;
    warnLogs.length = 0;
    errorLogs.length = 0;
    await assert.rejects(() =>
      generateContextSuggestions(secretKey, payload, {
        retryBackoffMs: 10,
        invokeAttempt: async () => {
          const err = new Error("UNAVAILABLE") as Error & { status: number };
          err.name = "ApiError";
          err.status = 503;
          throw err;
        },
      }),
    );
    assert.equal(infoLogs.length, 0);
    assert.equal(warnLogs.length, 1);
    const failedOutcome = errorLogs.find((call) => call[0] === "[suggestionService:fallback]");
    assert.ok(failedOutcome, "Failed fallback must emit structured fallback_outcome log");
    const failedEntry = failedOutcome[1] as Record<string, unknown>;
    assert.equal(failedEntry.primaryModel, GEMINI_MODEL);
    assert.equal(failedEntry.primaryFailureCode, "GEMINI_SERVICE_UNAVAILABLE");
    assert.equal(failedEntry.primaryFailureStatus, 503);
    assert.equal(failedEntry.fallbackModel, FALLBACK_GEMINI_MODEL);
    assert.equal(failedEntry.fallbackSucceeded, false);
    assert.equal(failedEntry.fallbackFailureCode, "GEMINI_SERVICE_UNAVAILABLE");
    assert.equal(failedEntry.fallbackFailureStatus, 503);
    assert.equal(typeof failedEntry.fallbackAttemptLatencyMs, "number");
    assert.equal(typeof failedEntry.totalRequestDurationMs, "number");
  } finally {
    console.info = origInfo;
    console.warn = origWarn;
    console.error = origError;
  }
});


