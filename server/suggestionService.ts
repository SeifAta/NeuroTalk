import { GoogleGenAI, ThinkingLevel, Type } from "@google/genai";
import type {
  ConversationContextSummary,
  ConversationTurn,
  OpportunityDecision,
  SuggestedResponse,
  SuggestionApiResponse,
  SuggestionRequestPayload,
} from "../src/types/suggestions.ts";

const GEMINI_MODEL = "gemini-3.5-flash-lite";
const TOTAL_SUGGESTION_BUDGET_MS = 12000;
const PER_ATTEMPT_TIMEOUT_MS = 7500;
const MIN_RETRY_REMAINING_MS = 3500;
const RETRY_BACKOFF_MS = 250;
const REQUIRED_CANDIDATE_COUNT = 3;

export type SuggestionServiceErrorCode =
  | "GEMINI_AUTH_FAILED"
  | "GEMINI_RATE_LIMITED"
  | "GEMINI_SERVICE_UNAVAILABLE"
  | "GEMINI_EMPTY_RESPONSE"
  | "GEMINI_MALFORMED_RESPONSE"
  | "GEMINI_INCOMPLETE_CANDIDATES"
  | "GEMINI_NETWORK_ERROR"
  | "GEMINI_TIMEOUT"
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

/**
 * Logically isolated Stage 1 evaluator: parses and validates the
 * response-opportunity detection output separately from candidates.
 */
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

/**
 * Normalizes the compact context summary maintained alongside rolling history.
 */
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

/**
 * Logically isolated Stage 2 validator/ranker: validates fields, removes
 * duplicates, sorts by contextual relevance, and enforces exactly 3 candidates
 * when an opportunity exists (or 0 when not).
 */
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

  // Sort by contextual relevance descending, then deduplicate exact/trivial matches.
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

function formatConversationForPrompt(
  history: ConversationTurn[],
  latestFinalUtterance: ConversationTurn,
  activePartialText?: string,
  previousContextSummary?: ConversationContextSummary | null,
): string {
  const sections: string[] = [];

  if (previousContextSummary) {
    sections.push(
      [
        "Prior compact context summary:",
        `- Topic: ${previousContextSummary.currentTopic}`,
        `- Summary: ${previousContextSummary.summaryLine}`,
        previousContextSummary.discussionPoints.length > 0
          ? `- Key points: ${previousContextSummary.discussionPoints.join(" | ")}`
          : null,
      ]
        .filter(Boolean)
        .join("\n"),
    );
  }

  const lines = history.map((turn) => {
    const speakerLabel =
      turn.role === "user"
        ? "User (explicitly confirmed reply)"
        : "Other speaker";
    const statusTag = turn.isFinal ? "final" : "live partial";
    return `[${turn.timestamp}] ${speakerLabel} (${statusTag}): ${turn.text}`;
  });

  const alreadyContainsLatest = history.some(
    (t) => t.turnKey === latestFinalUtterance.turnKey && t.isFinal,
  );

  if (!alreadyContainsLatest) {
    lines.push(
      `[${latestFinalUtterance.timestamp}] Other speaker (final): ${latestFinalUtterance.text}`,
    );
  }

  const trimmedPartial = activePartialText?.trim();
  if (trimmedPartial) {
    lines.push(
      `[Live developing partial — speaker may still be talking]: ${trimmedPartial}`,
    );
  }

  sections.push(
    ["Rolling conversation transcript (oldest to newest):", ...lines].join(
      "\n",
    ),
  );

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

/**
 * Pure parser/normalizer for raw Gemini JSON text. Ensures a valid
 * `shouldSuggest: false` decision ALWAYS yields an empty suggestions array
 * regardless of spurious candidate items, while throwing explicit errors on
 * malformed or incomplete `shouldSuggest: true` output.
 */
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

async function runWithTimeout<T>(promise: Promise<T>, timeoutMs: number): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([
      promise,
      new Promise<never>((_, reject) => {
        timer = setTimeout(() => {
          reject(
            new SuggestionServiceError(
              "GEMINI_TIMEOUT",
              504,
              "The suggestion request timed out. Please try again.",
            ),
          );
        }, timeoutMs);
      }),
    ]);
  } finally {
    if (timer !== undefined) clearTimeout(timer);
  }
}

async function invokeGeminiOnce(
  ai: GoogleGenAI,
  payload: SuggestionRequestPayload,
  attemptTimeoutMs: number,
): Promise<SuggestionApiResponse> {
  const transcriptBlock = formatConversationForPrompt(
    payload.history,
    payload.latestFinalUtterance,
    payload.activePartialText,
    payload.previousContextSummary,
  );

  const systemInstruction = [
    "You are NeuroTalk, a context-aware assistive communication engine helping someone with speech difficulties participate in a live English conversation.",
    "Preserve natural speech disfluencies and short acknowledgments ('yeah', 'okay', 'well', 'you know') in context when understanding what the speaker meant.",
    "",
    "Perform two logically distinct steps in one response:",
    "STEP 1 — Evolving Context & Response-Opportunity Detection:",
    "- Maintain a compact context summary: currentTopic (2-6 words), summaryLine (one brief factual sentence summarizing the conversation so far), and up to 3 discussionPoints grounded strictly in the transcript.",
    payload.forceSuggest
      ? "- The user explicitly asked for suggestions right now: set opportunity.shouldSuggest = true and explain the conversational opening."
      : [
          "- Evaluate the full evolving conversation rather than treating every utterance in isolation.",
          "- Set opportunity.shouldSuggest = true ONLY when a meaningful conversational response opportunity currently exists (e.g., an active direct question, proposal, request, clear turn handoff, or an acknowledgment responding to an active open prompt).",
          "- SELF-ANSWERED QUESTIONS: If the same speaker asks a question and then answers or resolves it themselves in the immediately following utterance (e.g., asking 'What are you doing today in the hospital?' and then saying 'Yeah, I'm waiting for the results.'), treat that follow-up as resolving their own turn and set opportunity.shouldSuggest = false unless it explicitly invites a reply from the user.",
          "- TOPIC SHIFTS & UNANSWERED QUESTIONS: If the speaker asked an earlier question, received no answer, and has now shifted to an unrelated topic or ongoing story without returning to that question or inviting a reply, treat the earlier question as superseded and set opportunity.shouldSuggest = false unless the new utterance itself clearly invites a response.",
          "- SHORT ACKNOWLEDGMENTS: For brief turns like 'Yeah', 'Right', 'Okay', or 'Sure', check whether they respond to an active open question/proposal or keep the floor open for the user; if they are only casual backchannels after a statement or after a topic shift with no open prompt, set opportunity.shouldSuggest = false.",
          "- Set opportunity.shouldSuggest = false if the speaker is still mid-thought, narrating casually without inviting a reply, or giving an isolated backchannel.",
        ].join("\n"),
    "",
    "STEP 2 — Contextually Appropriate Candidate Generation:",
    "- If opportunity.shouldSuggest is false, you MUST return candidates = [].",
    "- If opportunity.shouldSuggest is true, generate 4 distinct, natural spoken-English sentence-only candidate responses (so deduplication reliably yields 3 distinct options).",
    "- DO NOT force candidates into fixed templates or rigid categories. Choose responses that genuinely fit this exact conversational moment while maintaining meaningful diversity (for example: varied stances, helpful follow-ups, clarifications, or natural ways to move the conversation forward).",
    "- Give each candidate a short 1-3 word intentLabel describing what it naturally does in this moment (e.g., 'Agree', 'Ask timing', 'Offer alternative', 'Clarify detail', 'Defer politely').",
    "- STRICT NON-INVENTION RULE: Never fabricate the user's personal preferences, emotions, memories, schedules, names, or personal facts, and never invent user intentions not grounded in the transcript. Use neutral, realistic, or clarifying phrasings when details are unknown.",
    "- Keep each candidate 1-2 concise plain-text sentences with no quotes or bullet markers.",
  ].join("\n");

  const prompt = [
    transcriptBlock,
    "",
    `Latest finalized speaker utterance: "${payload.latestFinalUtterance.text}"`,
    "Evaluate Step 1 (evolving context + opportunity decision) and, only if shouldSuggest is true, Step 2 (diverse contextually fitting candidates; otherwise candidates: []).",
  ].join("\n");

  const response = await runWithTimeout(
    ai.models.generateContent({
      model: GEMINI_MODEL,
      contents: prompt,
      config: {
        systemInstruction,
        responseMimeType: "application/json",
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            opportunity: {
              type: Type.OBJECT,
              description: "Stage 1: Logical response-opportunity decision.",
              properties: {
                shouldSuggest: {
                  type: Type.BOOLEAN,
                  description:
                    "True only if a meaningful conversational response opportunity currently exists.",
                },
                reason: {
                  type: Type.STRING,
                  description:
                    "One concise plain-English sentence explaining the opportunity decision.",
                },
              },
              required: ["shouldSuggest", "reason"],
            },
            context: {
              type: Type.OBJECT,
              description: "Compact rolling context summary.",
              properties: {
                currentTopic: {
                  type: Type.STRING,
                  description: "Concise 2-6 word summary of the current topic.",
                },
                summaryLine: {
                  type: Type.STRING,
                  description:
                    "One concise factual sentence summarizing the conversation state.",
                },
                discussionPoints: {
                  type: Type.ARRAY,
                  items: { type: Type.STRING },
                  description:
                    "Up to 3 brief factual points grounded in the transcript.",
                },
              },
              required: ["currentTopic", "summaryLine", "discussionPoints"],
            },
            candidates: {
              type: Type.ARRAY,
              description:
                "Stage 2: Empty array when opportunity.shouldSuggest is false; otherwise 4 diverse, contextually appropriate sentence-only responses.",
              items: {
                type: Type.OBJECT,
                properties: {
                  text: {
                    type: Type.STRING,
                    description:
                      "1-2 natural spoken English sentences with zero invented personal facts.",
                  },
                  intentLabel: {
                    type: Type.STRING,
                    description:
                      "Concise 1-3 word description of the candidate's conversational role.",
                  },
                  relevanceScore: {
                    type: Type.NUMBER,
                    description: "Contextual relevance score from 0.0 to 1.0.",
                  },
                },
                required: ["text", "intentLabel", "relevanceScore"],
              },
            },
          },
          required: ["opportunity", "context", "candidates"],
        },
      },
    }),
    attemptTimeoutMs,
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
  totalBudgetMs?: number;
  perAttemptTimeoutMs?: number;
  retryBackoffMs?: number;
  invokeAttempt?: (
    payload: SuggestionRequestPayload,
    attemptTimeoutMs: number,
  ) => Promise<SuggestionApiResponse>;
}

export async function generateContextSuggestions(
  apiKey: string,
  payload: SuggestionRequestPayload,
  options?: GenerateSuggestionsOptions,
): Promise<SuggestionApiResponse> {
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
  const retryBackoffMs = options?.retryBackoffMs ?? RETRY_BACKOFF_MS;
  const runAttempt =
    options?.invokeAttempt ??
    ((reqPayload: SuggestionRequestPayload, timeoutMs: number) =>
      invokeGeminiOnce(ai, reqPayload, timeoutMs));

  const deadline = Date.now() + totalBudgetMs;
  const maxAttempts = 2;
  let lastError: SuggestionServiceError | null = null;

  for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
    const remainingBeforeAttempt = deadline - Date.now();
    if (remainingBeforeAttempt <= 0) {
      throw (
        lastError ??
        new SuggestionServiceError(
          "GEMINI_TIMEOUT",
          504,
          "The suggestion request timed out. Please try again.",
        )
      );
    }

    const attemptTimeoutMs = Math.min(
      perAttemptTimeoutMs,
      remainingBeforeAttempt,
    );

    try {
      return await runAttempt(payload, attemptTimeoutMs);
    } catch (err) {
      const mapped = mapProviderException(err);
      lastError = mapped;
      logSuggestionFailure("invokeGeminiOnce", attempt, mapped, err);

      const remainingAfterAttempt = deadline - Date.now();
      const isRetryable =
        attempt < maxAttempts &&
        remainingAfterAttempt >= MIN_RETRY_REMAINING_MS + retryBackoffMs &&
        (mapped.code === "GEMINI_EMPTY_RESPONSE" ||
          mapped.code === "GEMINI_MALFORMED_RESPONSE" ||
          mapped.code === "GEMINI_INCOMPLETE_CANDIDATES" ||
          mapped.code === "GEMINI_SERVICE_UNAVAILABLE" ||
          mapped.code === "GEMINI_NETWORK_ERROR");

      if (!isRetryable) {
        throw mapped;
      }

      if (retryBackoffMs > 0) {
        await new Promise((resolve) => setTimeout(resolve, retryBackoffMs));
      }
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
