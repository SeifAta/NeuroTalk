import { GoogleGenAI, ThinkingLevel, Type } from "@google/genai";
import type {
  ConversationContextSummary,
  ConversationTurn,
  OpportunityDecision,
  SuggestedResponse,
  SuggestionApiResponse,
  SuggestionRequestPayload,
} from "../src/types/suggestions.ts";

export const GEMINI_MODEL = "gemini-3.1-flash-lite";
export const FALLBACK_GEMINI_MODEL = "gemini-4-hydrogen";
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
  | "GEMINI_MODEL_NOT_FOUND"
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
    .replace(/Bearer\s+[A-Za-z0-9._~+/=-]+/gi, "Bearer [REDACTED]")
    .replace(/(api[_-]?key|token|authorization)=([^&\s]+)/gi, "$1=[REDACTED]")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, 260);
}

export interface FallbackOutcomeLog {
  event: "fallback_outcome";
  primaryModel: string;
  primaryFailureCode: SuggestionServiceErrorCode;
  primaryFailureStatus: number;
  fallbackModel: string;
  fallbackAttemptLatencyMs: number;
  fallbackSucceeded: boolean;
  fallbackFailureCode?: SuggestionServiceErrorCode;
  fallbackFailureStatus?: number;
  totalRequestDurationMs: number;
}

function logSuggestionFailure(
  stage: string,
  attempt: number,
  mapped: SuggestionServiceError,
  rawErr: unknown,
  modelUsed: string = GEMINI_MODEL,
  level: "warn" | "error" = "error",
): void {
  const errObj = rawErr as {
    name?: string;
    message?: string;
    status?: number;
    code?: string | number;
  };
  const logger = level === "warn" ? console.warn : console.error;
  logger("[suggestionService]", {
    stage,
    model: modelUsed,
    attempt,
    mappedCode: mapped.code,
    mappedStatus: mapped.status,
    rawName: errObj?.name ?? "Unknown",
    rawStatus: errObj?.status ?? null,
    rawCode: errObj?.code ?? null,
    detail: redactErrorDetails(errObj?.message ?? String(rawErr)),
  });
}

function logFallbackOutcome(entry: FallbackOutcomeLog): void {
  const logger = entry.fallbackSucceeded ? console.info : console.error;
  logger("[suggestionService:fallback]", entry);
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

interface ExtractedProviderErrorMetadata {
  name?: string;
  httpStatus?: number;
  providerStatus?: string;
  providerReason?: string;
  errorCode?: string | number;
  detailMessage: string;
}

function extractProviderErrorMetadata(
  err: unknown,
): ExtractedProviderErrorMetadata {
  const errObj = err as {
    name?: unknown;
    message?: unknown;
    status?: unknown;
    code?: unknown;
    error?: { code?: unknown; status?: unknown; message?: unknown };
  };

  const name = typeof errObj?.name === "string" ? errObj.name : undefined;
  const rawMessage =
    typeof errObj?.message === "string" ? errObj.message : String(err);
  let httpStatus =
    typeof errObj?.status === "number" && Number.isFinite(errObj.status)
      ? errObj.status
      : undefined;
  let providerStatus =
    typeof errObj?.error?.status === "string"
      ? errObj.error.status.toUpperCase()
      : undefined;
  let providerReason: string | undefined;
  let detailMessage = rawMessage;

  if (httpStatus === undefined && typeof errObj?.error?.code === "number") {
    httpStatus = errObj.error.code;
  }

  const trimmed = rawMessage.trim();
  const jsonStart = trimmed.indexOf("{");
  const jsonEnd = trimmed.lastIndexOf("}");
  if (jsonStart !== -1 && jsonEnd > jsonStart) {
    try {
      const parsed = JSON.parse(trimmed.slice(jsonStart, jsonEnd + 1)) as {
        error?: {
          code?: unknown;
          status?: unknown;
          message?: unknown;
          details?: Array<{ reason?: unknown }>;
        };
        code?: unknown;
        status?: unknown;
        message?: unknown;
      };
      const nested = parsed.error ?? parsed;
      if (httpStatus === undefined && typeof nested.code === "number") {
        httpStatus = nested.code;
      }
      if (!providerStatus && typeof nested.status === "string") {
        providerStatus = nested.status.toUpperCase();
      }
      if (typeof nested.message === "string" && nested.message.trim()) {
        detailMessage = nested.message;
      }
      if (Array.isArray(parsed.error?.details)) {
        const reasonItem = parsed.error.details.find(
          (d) => typeof d?.reason === "string",
        );
        if (typeof reasonItem?.reason === "string") {
          providerReason = reasonItem.reason.toUpperCase();
        }
      }
    } catch {
      // Non-JSON error message; fall back to rawMessage.
    }
  }

  const errorCode =
    typeof errObj?.code === "string" || typeof errObj?.code === "number"
      ? errObj.code
      : undefined;

  return {
    name,
    httpStatus,
    providerStatus,
    providerReason,
    errorCode,
    detailMessage,
  };
}

export function mapProviderException(err: unknown): SuggestionServiceError {
  if (err instanceof SuggestionServiceError) {
    return err;
  }

  const meta = extractProviderErrorMetadata(err);
  const lower = `${meta.detailMessage} ${String((err as { message?: unknown })?.message ?? "")}`.toLowerCase();

  // 1. Explicit Abort/Timeout DOM exceptions take immediate precedence.
  if (meta.name === "TimeoutError" || meta.name === "AbortError") {
    return new SuggestionServiceError(
      "GEMINI_TIMEOUT",
      504,
      "The suggestion request timed out. Please try again.",
    );
  }

  // 2. Prefer structured HTTP status and provider status/reason codes over substrings.
  if (
    meta.httpStatus === 401 ||
    meta.httpStatus === 403 ||
    meta.providerStatus === "UNAUTHENTICATED" ||
    meta.providerStatus === "PERMISSION_DENIED" ||
    meta.providerReason === "API_KEY_INVALID"
  ) {
    return new SuggestionServiceError(
      "GEMINI_AUTH_FAILED",
      401,
      "Gemini API authentication failed. Verify GEMINI_API_KEY in Settings > Secrets.",
    );
  }

  if (
    meta.httpStatus === 429 ||
    meta.providerStatus === "RESOURCE_EXHAUSTED"
  ) {
    return new SuggestionServiceError(
      "GEMINI_RATE_LIMITED",
      429,
      "Gemini suggestion quota was temporarily exceeded. Please wait a moment and try again.",
    );
  }

  if (meta.httpStatus === 404 || meta.providerStatus === "NOT_FOUND") {
    return new SuggestionServiceError(
      "GEMINI_MODEL_NOT_FOUND",
      404,
      "The configured Gemini suggestion model or resource was not found.",
    );
  }

  if (
    meta.httpStatus === 500 ||
    meta.httpStatus === 502 ||
    meta.httpStatus === 503 ||
    meta.providerStatus === "INTERNAL" ||
    meta.providerStatus === "BAD_GATEWAY" ||
    meta.providerStatus === "UNAVAILABLE"
  ) {
    return new SuggestionServiceError(
      "GEMINI_SERVICE_UNAVAILABLE",
      503,
      "The Gemini suggestion model is temporarily busy. Please try again shortly.",
    );
  }

  if (meta.httpStatus === 504 || meta.providerStatus === "DEADLINE_EXCEEDED") {
    return new SuggestionServiceError(
      "GEMINI_TIMEOUT",
      504,
      "The suggestion request timed out. Please try again.",
    );
  }

  if (
    meta.httpStatus === 400 ||
    meta.providerStatus === "INVALID_ARGUMENT"
  ) {
    if (
      lower.includes("api_key_invalid") ||
      lower.includes("api key not valid")
    ) {
      return new SuggestionServiceError(
        "GEMINI_AUTH_FAILED",
        401,
        "Gemini API authentication failed. Verify GEMINI_API_KEY in Settings > Secrets.",
      );
    }
    return new SuggestionServiceError(
      "GEMINI_SUGGESTION_FAILED",
      502,
      "Unable to generate response suggestions right now.",
    );
  }

  // 3. Structured network error codes.
  const upperErrCode =
    typeof meta.errorCode === "string" ? meta.errorCode.toUpperCase() : "";
  if (
    upperErrCode === "ENOTFOUND" ||
    upperErrCode === "ECONNREFUSED" ||
    upperErrCode === "ECONNRESET" ||
    upperErrCode === "EAI_AGAIN" ||
    upperErrCode === "UND_ERR_CONNECT_TIMEOUT"
  ) {
    return new SuggestionServiceError(
      "GEMINI_NETWORK_ERROR",
      502,
      "Network error while contacting the suggestion service. Check your connection and try again.",
    );
  }

  // 4. Unstructured message substring fallbacks when no structured status/code exists.
  if (
    lower.includes("timed out") ||
    lower.includes("timeout") ||
    lower.includes("deadline_exceeded")
  ) {
    return new SuggestionServiceError(
      "GEMINI_TIMEOUT",
      504,
      "The suggestion request timed out. Please try again.",
    );
  }

  if (
    lower.includes("api_key_invalid") ||
    lower.includes("permission_denied") ||
    lower.includes("unauthenticated") ||
    lower.includes("invalid api key")
  ) {
    return new SuggestionServiceError(
      "GEMINI_AUTH_FAILED",
      401,
      "Gemini API authentication failed. Verify GEMINI_API_KEY in Settings > Secrets.",
    );
  }

  if (
    lower.includes("resource_exhausted") ||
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
    lower.includes("high demand") ||
    lower.includes("service unavailable") ||
    lower.includes("temporarily unavailable")
  ) {
    return new SuggestionServiceError(
      "GEMINI_SERVICE_UNAVAILABLE",
      503,
      "The Gemini suggestion model is temporarily busy. Please try again shortly.",
    );
  }

  if (
    lower.includes("fetch failed") ||
    lower.includes("network error") ||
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

  if (
    lower.includes("not_found") ||
    lower.includes("model is not found") ||
    lower.includes("was not found")
  ) {
    return new SuggestionServiceError(
      "GEMINI_MODEL_NOT_FOUND",
      404,
      "The configured Gemini suggestion model or resource was not found.",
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

export function buildGeminiRequestConfig(
  payload: SuggestionRequestPayload,
  model: string = GEMINI_MODEL,
  abortSignal?: AbortSignal,
) {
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

  return {
    model,
    contents: prompt,
    config: {
      systemInstruction,
      responseMimeType: "application/json",
      responseSchema: SUGGESTION_RESPONSE_SCHEMA,
      ...(model === FALLBACK_GEMINI_MODEL
        ? { thinkingConfig: { thinkingLevel: ThinkingLevel.LOW } }
        : {}),
      ...(abortSignal ? { abortSignal } : {}),
    },
  };
}

async function invokeGeminiOnce(
  ai: GoogleGenAI,
  payload: SuggestionRequestPayload,
  _attemptTimeoutMs: number,
  abortSignal: AbortSignal,
  model: string = GEMINI_MODEL,
): Promise<SuggestionApiResponse> {
  const requestParams = buildGeminiRequestConfig(payload, model, abortSignal);
  const response = await runWithAbortSignal(
    ai.models.generateContent(requestParams),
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
    model: string,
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
      model: string,
    ) => invokeGeminiOnce(ai, reqPayload, timeoutMs, signal, model));

  const requestStartedAt = Date.now();
  const deadline = requestStartedAt + totalBudgetMs;
  const maxAttempts = 2;
  let lastError: SuggestionServiceError | null = null;
  let primaryFailureInfo: {
    model: string;
    code: SuggestionServiceErrorCode;
    status: number;
  } | null = null;

  for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
    if (callerSignal?.aborted) {
      throw createCancelledError();
    }

    const remainingBeforeAttempt = deadline - Date.now();
    if (remainingBeforeAttempt <= 0) {
      throw lastError ?? createTimeoutError();
    }

    const attemptModel = attempt === 1 ? GEMINI_MODEL : FALLBACK_GEMINI_MODEL;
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
        runAttempt(
          payload,
          attemptTimeoutMs,
          attemptController.signal,
          attemptModel,
        ),
        attemptController.signal,
      );
      if (attempt === 2 && primaryFailureInfo) {
        logFallbackOutcome({
          event: "fallback_outcome",
          primaryModel: primaryFailureInfo.model,
          primaryFailureCode: primaryFailureInfo.code,
          primaryFailureStatus: primaryFailureInfo.status,
          fallbackModel: attemptModel,
          fallbackAttemptLatencyMs: Date.now() - attemptStartedAt,
          fallbackSucceeded: true,
          totalRequestDurationMs: Date.now() - requestStartedAt,
        });
      }
      return result;
    } catch (err) {
      const attemptElapsedMs = Date.now() - attemptStartedAt;

      if (callerSignal?.aborted) {
        const cancelled = createCancelledError();
        logSuggestionFailure(
          "invokeGeminiOnce",
          attempt,
          cancelled,
          err,
          attemptModel,
          "warn",
        );
        if (attempt === 2 && primaryFailureInfo) {
          logFallbackOutcome({
            event: "fallback_outcome",
            primaryModel: primaryFailureInfo.model,
            primaryFailureCode: primaryFailureInfo.code,
            primaryFailureStatus: primaryFailureInfo.status,
            fallbackModel: attemptModel,
            fallbackAttemptLatencyMs: attemptElapsedMs,
            fallbackSucceeded: false,
            fallbackFailureCode: cancelled.code,
            fallbackFailureStatus: cancelled.status,
            totalRequestDurationMs: Date.now() - requestStartedAt,
          });
        }
        throw cancelled;
      }

      const mapped = attemptTimedOut
        ? createTimeoutError()
        : mapProviderException(err);
      lastError = mapped;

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

      logSuggestionFailure(
        "invokeGeminiOnce",
        attempt,
        mapped,
        err,
        attemptModel,
        isRetryable ? "warn" : "error",
      );

      if (attempt === 2 && primaryFailureInfo) {
        logFallbackOutcome({
          event: "fallback_outcome",
          primaryModel: primaryFailureInfo.model,
          primaryFailureCode: primaryFailureInfo.code,
          primaryFailureStatus: primaryFailureInfo.status,
          fallbackModel: attemptModel,
          fallbackAttemptLatencyMs: attemptElapsedMs,
          fallbackSucceeded: false,
          fallbackFailureCode: mapped.code,
          fallbackFailureStatus: mapped.status,
          totalRequestDurationMs: Date.now() - requestStartedAt,
        });
      }

      if (!isRetryable) {
        throw mapped;
      }

      primaryFailureInfo = {
        model: attemptModel,
        code: mapped.code,
        status: mapped.status,
      };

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

