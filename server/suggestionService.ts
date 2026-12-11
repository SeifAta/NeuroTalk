import { GoogleGenAI, Type } from "@google/genai";
import type {
  ConversationContextSummary,
  ConversationTurn,
  OpportunityDecision,
  SuggestedResponse,
  SuggestionApiResponse,
  SuggestionRequestPayload,
} from "../src/types/suggestions.ts";

export const GEMINI_MODEL = "gemini-3.5-flash-lite";
export const TOTAL_SUGGESTION_BUDGET_MS = 12000;
export const PER_ATTEMPT_TIMEOUT_MS = 8500;
export const MIN_RETRY_REMAINING_MS = 3000;
export const RETRY_BACKOFF_MS = 250;
const REQUIRED_CANDIDATE_COUNT = 3;
const MAX_SUMMARY_HISTORY_TURNS = 8;
const MAX_NO_SUMMARY_HISTORY_TURNS = 14;

export type SuggestionServiceErrorCode =
  | "GEMINI_AUTH_FAILED"
  | "GEMINI_RATE_LIMITED"
  | "GEMINI_SERVICE_UNAVAILABLE"
  | "GEMINI_EMPTY_RESPONSE"
  | "GEMINI_MALFORMED_RESPONSE"
  | "GEMINI_INCOMPLETE_CANDIDATES"
  | "GEMINI_NETWORK_ERROR"
  | "GEMINI_TIMEOUT"
  | "GEMINI_REQUEST_CANCELLED"
  | "GEMINI_SUGGESTION_FAILED";

export class SuggestionServiceError extends Error {
  code: SuggestionServiceErrorCode;
  status: number;

  constructor(
    code: SuggestionServiceErrorCode,
    status: number,
    message: string,
  ) {
    super(message);
    this.name = "SuggestionServiceError";
    this.code = code;
    this.status = status;
  }
}

interface RawGeminiCandidate {
  text?: unknown;
  intentLabel?: unknown;
  relevanceScore?: unknown;
}

interface RawGeminiOutput {
  opportunity?: {
    shouldSuggest?: unknown;
    reason?: unknown;
  };
  context?: {
    currentTopic?: unknown;
    summaryLine?: unknown;
    discussionPoints?: unknown;
  };
  candidates?: unknown;
}

function sanitizeSentenceText(raw: string): string {
  return raw
    .trim()
    .replace(/^[-*•\d.)\s]+/, "")
    .replace(/^["']|["']$/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

function normalizeDuplicateKey(text: string): string {
  return text
    .toLowerCase()
    .replace(/[.!?]+$/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

function redactErrorDetails(raw: string): string {
  return raw
    .replace(/AIza[0-9A-Za-z_-]{10,}/g, "[REDACTED_KEY]")
    .replace(/(api[_-]?key|token|authorization)=([^&\s]+)/gi, "$1=[REDACTED]")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, 260);
}

function logSuggestionFailure(
  stage: string,
  attempt: number,
  mapped: SuggestionServiceError,
  rawErr: unknown,
): void {
  const errObj = rawErr as {
    name?: string;
    message?: string;
    status?: number;
    code?: string | number;
  };
  console.error("[suggestionService]", {
    stage,
    model: GEMINI_MODEL,
    attempt,
    mappedCode: mapped.code,
    mappedStatus: mapped.status,
    rawName: errObj?.name ?? "Unknown",
    rawStatus: errObj?.status ?? null,
    rawCode: errObj?.code ?? null,
    detail: redactErrorDetails(errObj?.message ?? String(rawErr)),
  });
}

function normalizeOpportunityDecision(
  raw: RawGeminiOutput["opportunity"],
  forceSuggest: boolean,
): OpportunityDecision {
  if (!forceSuggest && (!raw || typeof raw.shouldSuggest !== "boolean")) {
    throw new SuggestionServiceError(
      "GEMINI_MALFORMED_RESPONSE",
      502,
      "Gemini returned an incomplete opportunity decision.",
    );
  }

  const detected = raw?.shouldSuggest === true;
  const shouldSuggest = forceSuggest ? true : detected;
  const rawReason = typeof raw?.reason === "string" ? raw.reason.trim() : "";

  const reason = rawReason
    ? rawReason
    : shouldSuggest
      ? "The speaker's turn opens a natural point for a reply."
      : "No clear response opportunity detected yet.";

  return {
    shouldSuggest,
    reason,
  };
}

function normalizeContextSummary(
  raw: RawGeminiOutput["context"],
  previous?: ConversationContextSummary | null,
): ConversationContextSummary {
  const currentTopic =
    typeof raw?.currentTopic === "string" && raw.currentTopic.trim()
      ? raw.currentTopic.trim()
      : previous?.currentTopic ?? "General conversation";

  const summaryLine =
    typeof raw?.summaryLine === "string" && raw.summaryLine.trim()
      ? raw.summaryLine.trim()
      : previous?.summaryLine ?? currentTopic;

  const discussionPoints = Array.isArray(raw?.discussionPoints)
    ? raw.discussionPoints
        .filter((p): p is string => typeof p === "string" && p.trim().length > 0)
        .map((p) => p.trim())
        .slice(0, 3)
    : previous?.discussionPoints ?? [];

  return {
    currentTopic,
    summaryLine,
    discussionPoints,
  };
}

function validateAndRankCandidates(
  rawCandidates: unknown,
  turnKey: string,
  shouldSuggest: boolean,
): SuggestedResponse[] {
  if (!shouldSuggest) {
    return [];
  }

  if (!Array.isArray(rawCandidates)) {
    return [];
  }

  const parsed: Array<{
    text: string;
    intentLabel?: string;
    relevanceScore: number;
  }> = [];

  for (const item of rawCandidates) {
    if (!item || typeof item !== "object") continue;
    const rec = item as RawGeminiCandidate;
    if (typeof rec.text !== "string") continue;

    const text = sanitizeSentenceText(rec.text);
    if (text.length < 2) continue;

    const intentLabel =
      typeof rec.intentLabel === "string" && rec.intentLabel.trim()
        ? rec.intentLabel.trim().slice(0, 36)
        : undefined;

    const relevanceScore =
      typeof rec.relevanceScore === "number" &&
      Number.isFinite(rec.relevanceScore)
        ? Math.max(0, Math.min(1, rec.relevanceScore))
        : 0.7;

    parsed.push({
      text,
      intentLabel,
      relevanceScore,
    });
  }

  parsed.sort((a, b) => b.relevanceScore - a.relevanceScore);

  const seen = new Set<string>();
  const unique: SuggestedResponse[] = [];

  for (const candidate of parsed) {
    const key = normalizeDuplicateKey(candidate.text);
    if (!key || seen.has(key)) continue;
    seen.add(key);

    unique.push({
      id: `${turnKey}:cand:${unique.length + 1}`,
      rank: unique.length + 1,
      text: candidate.text,
      ...(candidate.intentLabel ? { intentLabel: candidate.intentLabel } : {}),
      relevanceScore: Number(candidate.relevanceScore.toFixed(2)),
    });

    if (unique.length === REQUIRED_CANDIDATE_COUNT) {
      break;
    }
  }

  return unique;
}

function extractQuotedTextFromSummaryPoint(point: string): string {
  const match = point.match(/"([^"]+)"/);
  return match ? match[1].replace(/…$/, "").trim().toLowerCase() : "";
}

function isPointDuplicatedInTurns(
  point: string,
  turns: ConversationTurn[],
): boolean {
  const quoted = extractQuotedTextFromSummaryPoint(point);
  const normalizedPoint = point.trim().toLowerCase();

  return turns.some((turn) => {
    const normalizedTurn = turn.text.trim().toLowerCase();
    if (!normalizedTurn) return false;
    if (quoted && normalizedTurn.startsWith(quoted)) return true;
    return normalizedPoint === normalizedTurn;
  });
}

export function selectTurnsForPrompt(
  history: ConversationTurn[],
  latestFinalUtterance: ConversationTurn,
  hasContextSummary: boolean,
): ConversationTurn[] {
  const maxTurns = hasContextSummary
    ? MAX_SUMMARY_HISTORY_TURNS
    : MAX_NO_SUMMARY_HISTORY_TURNS;

  const combined = [...history];
  const alreadyContainsLatest = combined.some(
    (t) => t.turnKey === latestFinalUtterance.turnKey && t.isFinal,
  );
  if (!alreadyContainsLatest) {
    combined.push(latestFinalUtterance);
  }

  if (combined.length <= maxTurns) {
    return combined;
  }

  const sliced = combined.slice(-maxTurns);
  const hasLatestInSlice = sliced.some(
    (t) => t.turnKey === latestFinalUtterance.turnKey,
  );
  if (hasLatestInSlice) {
    return sliced;
  }

  // Ensure latestFinalUtterance stays included while honoring the maxTurns cap.
  return [...combined.slice(-(maxTurns - 1)), latestFinalUtterance];
}

export function formatConversationForPrompt(
  history: ConversationTurn[],
  latestFinalUtterance: ConversationTurn,
  activePartialText?: string,
  previousContextSummary?: ConversationContextSummary | null,
): string {
  const hasSummary = Boolean(previousContextSummary);
  const selectedTurns = selectTurnsForPrompt(
    history,
    latestFinalUtterance,
    hasSummary,
  );
  const sections: string[] = [];

  if (previousContextSummary) {
    const nonDuplicatePoints = previousContextSummary.discussionPoints.filter(
      (point) => !isPointDuplicatedInTurns(point, selectedTurns),
    );
    sections.push(
      [
        "Prior summary:",
        `Topic: ${previousContextSummary.currentTopic}`,
        `Summary: ${previousContextSummary.summaryLine}`,
        nonDuplicatePoints.length > 0
          ? `Key points: ${nonDuplicatePoints.join(" | ")}`
          : null,
      ]
        .filter(Boolean)
        .join("\n"),
    );
  }

  const lines = selectedTurns.map((turn) => {
    const speakerLabel = turn.role === "user" ? "User (confirmed)" : "Speaker";
    const isLatest = turn.turnKey === latestFinalUtterance.turnKey;
    const tag = isLatest ? "latest final" : "final";
    return `[${turn.timestamp}] ${speakerLabel} (${tag}): ${turn.text}`;
  });

  const trimmedPartial = activePartialText?.trim();
  if (trimmedPartial) {
    lines.push(`[Live partial — speaker continuing]: ${trimmedPartial}`);
  }

  sections.push(["Transcript (oldest to newest):", ...lines].join("\n"));

  return sections.join("\n\n");
}

function extractJsonPayload(rawText: string): RawGeminiOutput {
  const trimmed = rawText.trim();
  if (!trimmed) {
    throw new SuggestionServiceError(
      "GEMINI_EMPTY_RESPONSE",
      502,
      "Gemini returned an empty response. Try requesting suggestions again.",
    );
  }

  const unfenced = trimmed
    .replace(/^```json\s*/i, "")
    .replace(/^```\s*/i, "")
    .replace(/\s*```$/i, "")
    .trim();

  let parsed: unknown;
  try {
    parsed = JSON.parse(unfenced);
  } catch {
    throw new SuggestionServiceError(
      "GEMINI_MALFORMED_RESPONSE",
      502,
      "Gemini returned malformed JSON while evaluating suggestions.",
    );
  }

  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new SuggestionServiceError(
      "GEMINI_MALFORMED_RESPONSE",
      502,
      "Gemini returned an unexpected response structure.",
    );
  }

  return parsed as RawGeminiOutput;
}

export function parseAndNormalizeGeminiSuggestionText(
  rawText: string,
  turnKey: string,
  options?: {
    previousContextSummary?: ConversationContextSummary | null;
    forceSuggest?: boolean;
  },
): SuggestionApiResponse {
  const parsed = extractJsonPayload(rawText);
  const forceSuggest = Boolean(options?.forceSuggest);

  const opportunity = normalizeOpportunityDecision(
    parsed.opportunity,
    forceSuggest,
  );
  const context = normalizeContextSummary(
    parsed.context,
    options?.previousContextSummary,
  );
  const suggestions = validateAndRankCandidates(
    parsed.candidates,
    turnKey,
    opportunity.shouldSuggest,
  );

  if (
    opportunity.shouldSuggest &&
    suggestions.length !== REQUIRED_CANDIDATE_COUNT
  ) {
    throw new SuggestionServiceError(
      "GEMINI_INCOMPLETE_CANDIDATES",
      502,
      "Suggestion service returned fewer than 3 distinct responses.",
    );
  }

  return {
    opportunity,
    context,
    suggestions: opportunity.shouldSuggest ? suggestions : [],
  };
}

export function mapProviderException(err: unknown): SuggestionServiceError {
  if (err instanceof SuggestionServiceError) {
    return err;
  }

  const domOrErr = err as { name?: string; message?: string; status?: number };
  const message = domOrErr?.message ?? String(err);
  const lower = message.toLowerCase();

  if (
    domOrErr?.name === "TimeoutError" ||
    domOrErr?.name === "AbortError" ||
    lower.includes("timed out") ||
    lower.includes("timeout")
  ) {
    return new SuggestionServiceError(
      "GEMINI_TIMEOUT",
      504,
      "The suggestion request timed out. Please try again.",
    );
  }

  if (
    domOrErr?.status === 401 ||
    domOrErr?.status === 403 ||
    lower.includes("api_key_invalid") ||
    lower.includes("permission_denied") ||
    lower.includes("api key")
  ) {
    return new SuggestionServiceError(
      "GEMINI_AUTH_FAILED",
      401,
      "Gemini API authentication failed. Verify GEMINI_API_KEY in Settings > Secrets.",
    );
  }

  if (
    domOrErr?.status === 429 ||
    lower.includes("resource_exhausted") ||
    lower.includes("429") ||
    lower.includes("quota") ||
    lower.includes("rate limit")
  ) {
    return new SuggestionServiceError(
      "GEMINI_RATE_LIMITED",
      429,
      "Gemini suggestion quota was temporarily exceeded. Please wait a moment and try again.",
    );
  }

  if (
    domOrErr?.status === 503 ||
    lower.includes('"code":503') ||
    lower.includes('"status":"unavailable"') ||
    lower.includes("high demand") ||
    lower.includes("service unavailable")
  ) {
    return new SuggestionServiceError(
      "GEMINI_SERVICE_UNAVAILABLE",
      503,
      "The Gemini suggestion model is temporarily busy. Please try again shortly.",
    );
  }

  if (
    lower.includes("fetch failed") ||
    lower.includes("network") ||
    lower.includes("enotfound") ||
    lower.includes("econnrefused") ||
    lower.includes("econnreset")
  ) {
    return new SuggestionServiceError(
      "GEMINI_NETWORK_ERROR",
      502,
      "Network error while contacting the suggestion service. Check your connection and try again.",
    );
  }

  return new SuggestionServiceError(
    "GEMINI_SUGGESTION_FAILED",
    502,
    "Unable to generate response suggestions right now.",
  );
}

function createCancelledError(): SuggestionServiceError {
  return new SuggestionServiceError(
    "GEMINI_REQUEST_CANCELLED",
    499,
    "The suggestion request was cancelled.",
  );
}

function createTimeoutError(): SuggestionServiceError {
  return new SuggestionServiceError(
    "GEMINI_TIMEOUT",
    504,
    "The suggestion request timed out. Please try again.",
  );
}

async function runWithAbortSignal<T>(
  promise: Promise<T>,
  signal: AbortSignal,
): Promise<T> {
  // Prevent Node.js unhandledRejection if `promise` rejects after abort wins the race.
  promise.catch(() => {});

  if (signal.aborted) {
    throw signal.reason ?? new DOMException("Aborted", "AbortError");
  }

  let onAbort: (() => void) | undefined;
  try {
    return await Promise.race([
      promise,
      new Promise<never>((_, reject) => {
        onAbort = () => {
          reject(signal.reason ?? new DOMException("Aborted", "AbortError"));
        };
        signal.addEventListener("abort", onAbort, { once: true });
      }),
    ]);
  } finally {
    if (onAbort) {
      signal.removeEventListener("abort", onAbort);
    }
  }
}

async function sleepWithAbort(
  delayMs: number,
  signal?: AbortSignal,
): Promise<void> {
  if (delayMs <= 0) {
    if (signal?.aborted) {
      throw createCancelledError();
    }
    return;
  }

  if (signal?.aborted) {
    throw createCancelledError();
  }

  await new Promise<void>((resolve, reject) => {
    let timer: ReturnType<typeof setTimeout> | undefined;
    const onAbort = () => {
      if (timer !== undefined) clearTimeout(timer);
      reject(createCancelledError());
    };

    timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, delayMs);

    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

const SUGGESTION_RESPONSE_SCHEMA = {
  type: Type.OBJECT,
  properties: {
    opportunity: {
      type: Type.OBJECT,
      properties: {
        shouldSuggest: { type: Type.BOOLEAN },
        reason: { type: Type.STRING },
      },
      required: ["shouldSuggest", "reason"],
    },
    context: {
      type: Type.OBJECT,
      properties: {
        currentTopic: { type: Type.STRING },
        summaryLine: { type: Type.STRING },
        discussionPoints: {
          type: Type.ARRAY,
          items: { type: Type.STRING },
        },
      },
      required: ["currentTopic", "summaryLine", "discussionPoints"],
    },
    candidates: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          text: { type: Type.STRING },
          intentLabel: { type: Type.STRING },
          relevanceScore: { type: Type.NUMBER },
        },
        required: ["text", "intentLabel", "relevanceScore"],
      },
    },
  },
  required: ["opportunity", "context", "candidates"],
} as const;

async function invokeGeminiOnce(
  ai: GoogleGenAI,
  payload: SuggestionRequestPayload,
  _attemptTimeoutMs: number,
  abortSignal: AbortSignal,
): Promise<SuggestionApiResponse> {
  const transcriptBlock = formatConversationForPrompt(
    payload.history,
    payload.latestFinalUtterance,
    payload.activePartialText,
    payload.previousContextSummary,
  );

  const systemInstruction = [
    "You are NeuroTalk, an assistive English communication engine helping someone with speech difficulties participate in live conversation.",
    "Preserve natural fillers and short acknowledgments when interpreting context.",
    "",
    "STEP 1 — Context & Opportunity:",
    "- Update context: currentTopic (2-6 words), summaryLine (1 brief factual sentence), and up to 3 transcript-grounded discussionPoints.",
    payload.forceSuggest
      ? "- User requested replies now: set opportunity.shouldSuggest = true with a 1-sentence reason."
      : [
          "- Evaluate the full conversation, not isolated lines.",
          "- opportunity.shouldSuggest = true ONLY for an active direct question, proposal, request, clear turn handoff, or acknowledgment to an open prompt.",
          "- Self-answered questions (speaker asks then answers themselves), topic shifts past an unanswered question, mid-thought narration, or casual backchannels without an open prompt => shouldSuggest = false.",
        ].join("\n"),
    "",
    "STEP 2 — Candidates:",
    "- If shouldSuggest is false, return candidates = [].",
    "- If shouldSuggest is true, return 4 distinct, natural spoken-English sentence-only replies (no quotes/bullets, 1-2 sentences each) with a 1-3 word intentLabel and relevanceScore (0.0-1.0).",
    "- Keep options diverse and tailored to this exact moment (no rigid templates). NEVER invent user preferences, emotions, memories, schedules, names, or facts not in the transcript.",
  ].join("\n");

  const prompt = `${transcriptBlock}\n\nEvaluate the latest finalized speaker turn.`;

  const response = await runWithAbortSignal(
    ai.models.generateContent({
      model: GEMINI_MODEL,
      contents: prompt,
      config: {
        systemInstruction,
        responseMimeType: "application/json",
        responseSchema: SUGGESTION_RESPONSE_SCHEMA,
        abortSignal,
      },
    }),
    abortSignal,
  );

  const rawText = response.text ?? "";
  return parseAndNormalizeGeminiSuggestionText(
    rawText,
    payload.latestFinalUtterance.turnKey,
    {
      previousContextSummary: payload.previousContextSummary,
      forceSuggest: payload.forceSuggest,
    },
  );
}

export interface GenerateSuggestionsOptions {
  signal?: AbortSignal;
  totalBudgetMs?: number;
  perAttemptTimeoutMs?: number;
  minRetryRemainingMs?: number;
  retryBackoffMs?: number;
  invokeAttempt?: (
    payload: SuggestionRequestPayload,
    attemptTimeoutMs: number,
    signal: AbortSignal,
  ) => Promise<SuggestionApiResponse>;
}

export async function generateContextSuggestions(
  apiKey: string,
  payload: SuggestionRequestPayload,
  options?: GenerateSuggestionsOptions,
): Promise<SuggestionApiResponse> {
  const callerSignal = options?.signal;
  if (callerSignal?.aborted) {
    throw createCancelledError();
  }

  const ai = new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        "User-Agent": "aistudio-build",
      },
    },
  });

  const totalBudgetMs = options?.totalBudgetMs ?? TOTAL_SUGGESTION_BUDGET_MS;
  const perAttemptTimeoutMs =
    options?.perAttemptTimeoutMs ?? PER_ATTEMPT_TIMEOUT_MS;
  const minRetryRemainingMs =
    options?.minRetryRemainingMs ?? MIN_RETRY_REMAINING_MS;
  const retryBackoffMs = options?.retryBackoffMs ?? RETRY_BACKOFF_MS;
  const runAttempt =
    options?.invokeAttempt ??
    ((
      reqPayload: SuggestionRequestPayload,
      timeoutMs: number,
      signal: AbortSignal,
    ) => invokeGeminiOnce(ai, reqPayload, timeoutMs, signal));

  const deadline = Date.now() + totalBudgetMs;
  const maxAttempts = 2;
  let lastError: SuggestionServiceError | null = null;

  for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
    if (callerSignal?.aborted) {
      throw createCancelledError();
    }

    const remainingBeforeAttempt = deadline - Date.now();
    if (remainingBeforeAttempt <= 0) {
      throw lastError ?? createTimeoutError();
    }

    const attemptTimeoutMs = Math.min(
      perAttemptTimeoutMs,
      remainingBeforeAttempt,
    );
    const attemptController = new AbortController();
    let attemptTimedOut = false;

    const timeoutTimer = setTimeout(() => {
      attemptTimedOut = true;
      attemptController.abort(createTimeoutError());
    }, attemptTimeoutMs);

    const onCallerAbort = () => {
      attemptController.abort(createCancelledError());
    };
    callerSignal?.addEventListener("abort", onCallerAbort, { once: true });

    const attemptStartedAt = Date.now();
    try {
      const result = await runWithAbortSignal(
        runAttempt(payload, attemptTimeoutMs, attemptController.signal),
        attemptController.signal,
      );
      return result;
    } catch (err) {
      if (callerSignal?.aborted) {
        const cancelled = createCancelledError();
        logSuggestionFailure("invokeGeminiOnce", attempt, cancelled, err);
        throw cancelled;
      }

      const attemptElapsedMs = Date.now() - attemptStartedAt;
      const mapped = attemptTimedOut
        ? createTimeoutError()
        : mapProviderException(err);
      lastError = mapped;
      logSuggestionFailure("invokeGeminiOnce", attempt, mapped, err);

      const remainingAfterAttempt = deadline - Date.now();
      const consumedFullAttemptTimeout =
        attemptTimedOut || attemptElapsedMs >= attemptTimeoutMs;
      const budgetAfterBackoff = remainingAfterAttempt - retryBackoffMs;

      const isRetryable =
        attempt < maxAttempts &&
        !consumedFullAttemptTimeout &&
        budgetAfterBackoff >= minRetryRemainingMs &&
        (mapped.code === "GEMINI_EMPTY_RESPONSE" ||
          mapped.code === "GEMINI_MALFORMED_RESPONSE" ||
          mapped.code === "GEMINI_INCOMPLETE_CANDIDATES" ||
          mapped.code === "GEMINI_SERVICE_UNAVAILABLE" ||
          mapped.code === "GEMINI_NETWORK_ERROR");

      if (!isRetryable) {
        throw mapped;
      }

      await sleepWithAbort(retryBackoffMs, callerSignal);
    } finally {
      clearTimeout(timeoutTimer);
      callerSignal?.removeEventListener("abort", onCallerAbort);
    }
  }

  throw (
    lastError ??
    new SuggestionServiceError(
      "GEMINI_SUGGESTION_FAILED",
      502,
      "Unable to generate response suggestions right now.",
    )
  );
}

