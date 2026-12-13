import "dotenv/config";
import express from "express";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { AssemblyAI } from "assemblyai";
import {
  generateContextSuggestions,
  SuggestionServiceError,
} from "./server/suggestionService.ts";
import {
  DEFAULT_PHONEME_TIMEOUT_MS,
  getSharedPhonemeService,
  MAX_PHONEME_BYTES,
  PHONEME_SAMPLE_RATE,
  validatePcm16Audio,
  type PhonemeService,
} from "./server/phonemeService.ts";
import {
  getSharedWellknownDiscoveryService,
  validateDiscoverToolsPayload,
  WellknownDiscoveryService,
  WellknownServiceError,
} from "./server/wellknownService.ts";
import { SERVER_BOOT_ID, SERVER_STARTED_AT } from "./server/versionInfo.ts";
import type {
  ConversationContextSummary,
  ConversationTurn,
  PhoneticEvidence,
  SuggestionMode,
  SuggestionRequestPayload,
} from "./src/types/suggestions.ts";
import type {
  UtteranceAcousticMetadata,
  UtteranceWordTiming,
} from "./src/types/transcription.ts";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const TOKEN_TTL_SECONDS = 60;
const MAX_SESSION_DURATION_SECONDS = 3600;

function classifyAssemblyAIError(message: string): {
  status: number;
  code: string;
  userMessage: string;
} {
  const normalized = message.toLowerCase();
  if (
    normalized.includes("unauthorized") ||
    normalized.includes("invalid api key") ||
    normalized.includes("authentication") ||
    normalized.includes("401") ||
    normalized.includes("403")
  ) {
    return {
      status: 401,
      code: "AUTH_FAILED",
      userMessage:
        "AssemblyAI rejected the server API key. Verify that ASSEMBLYAI_API_KEY is valid.",
    };
  }

  if (
    normalized.includes("insufficient funds") ||
    normalized.includes("credit card") ||
    normalized.includes("free tier")
  ) {
    return {
      status: 402,
      code: "BILLING_REQUIRED",
      userMessage: message,
    };
  }

  if (
    normalized.includes("429") ||
    normalized.includes("rate limit") ||
    normalized.includes("quota") ||
    normalized.includes("too many requests")
  ) {
    return {
      status: 429,
      code: "ASSEMBLYAI_RATE_LIMITED",
      userMessage:
        "AssemblyAI transcription quota or rate limit was exceeded. Please wait a moment and try again.",
    };
  }

  return {
    status: 502,
    code: "TOKEN_GENERATION_FAILED",
    userMessage:
      "Unable to generate a temporary transcription token from AssemblyAI.",
  };
}

function classifyGeminiError(message: string): {
  status: number;
  code: string;
  userMessage: string;
} {
  const normalized = message.toLowerCase();
  if (
    normalized.includes("api_key_invalid") ||
    normalized.includes("permission_denied") ||
    normalized.includes("api key") ||
    normalized.includes("401") ||
    normalized.includes("403")
  ) {
    return {
      status: 401,
      code: "GEMINI_AUTH_FAILED",
      userMessage:
        "Gemini API authentication failed. Verify GEMINI_API_KEY in Settings > Secrets.",
    };
  }

  if (
    normalized.includes("resource_exhausted") ||
    normalized.includes("429") ||
    normalized.includes("quota")
  ) {
    return {
      status: 429,
      code: "GEMINI_RATE_LIMITED",
      userMessage:
        "Gemini suggestion quota was temporarily exceeded. Please wait a moment and try again.",
    };
  }

  if (
    normalized.includes("503") ||
    normalized.includes("unavailable") ||
    normalized.includes("high demand")
  ) {
    return {
      status: 503,
      code: "GEMINI_SERVICE_UNAVAILABLE",
      userMessage:
        "The Gemini suggestion model is temporarily busy. Please try again shortly.",
    };
  }

  if (
    normalized.includes("timeout") ||
    normalized.includes("timed out") ||
    normalized.includes("deadline_exceeded")
  ) {
    return {
      status: 504,
      code: "GEMINI_TIMEOUT",
      userMessage: "The suggestion request timed out. Please try again.",
    };
  }

  return {
    status: 502,
    code: "GEMINI_SUGGESTION_FAILED",
    userMessage: "Unable to generate response suggestions right now.",
  };
}

const MAX_TURN_KEY_LENGTH = 160;
const MAX_TURN_TEXT_LENGTH = 2000;
const MAX_TIMESTAMP_LENGTH = 40;
const MAX_HISTORY_TURNS = 24;
const MAX_ACTIVE_PARTIAL_LENGTH = 1000;
const MAX_TOPIC_LENGTH = 120;
const MAX_SUMMARY_LINE_LENGTH = 400;
const MAX_DISCUSSION_POINTS = 5;
const MAX_DISCUSSION_POINT_LENGTH = 240;

type ValidationResult<T> =
  | { ok: true; value: T }
  | { ok: false; status: number; code: string; error: string };

function validateContextSummaryStrict(
  raw: unknown,
): ValidationResult<ConversationContextSummary | null> {
  if (raw === undefined || raw === null) {
    return { ok: true, value: null };
  }

  if (typeof raw !== "object" || Array.isArray(raw)) {
    return {
      ok: false,
      status: 400,
      code: "INVALID_PAYLOAD",
      error: "previousContextSummary must be a JSON object when provided.",
    };
  }

  const candidate = raw as Record<string, unknown>;
  if (
    typeof candidate.currentTopic !== "string" ||
    !candidate.currentTopic.trim()
  ) {
    return {
      ok: false,
      status: 400,
      code: "INVALID_PAYLOAD",
      error: "previousContextSummary.currentTopic must be a non-empty string.",
    };
  }

  const currentTopic = candidate.currentTopic.trim();
  if (currentTopic.length > MAX_TOPIC_LENGTH) {
    return {
      ok: false,
      status: 400,
      code: "PAYLOAD_TOO_LARGE",
      error: `previousContextSummary.currentTopic exceeds ${MAX_TOPIC_LENGTH} characters.`,
    };
  }

  if (
    candidate.summaryLine !== undefined &&
    typeof candidate.summaryLine !== "string"
  ) {
    return {
      ok: false,
      status: 400,
      code: "INVALID_PAYLOAD",
      error: "previousContextSummary.summaryLine must be a string.",
    };
  }

  const summaryLine =
    typeof candidate.summaryLine === "string" && candidate.summaryLine.trim()
      ? candidate.summaryLine.trim()
      : currentTopic;

  if (summaryLine.length > MAX_SUMMARY_LINE_LENGTH) {
    return {
      ok: false,
      status: 400,
      code: "PAYLOAD_TOO_LARGE",
      error: `previousContextSummary.summaryLine exceeds ${MAX_SUMMARY_LINE_LENGTH} characters.`,
    };
  }

  let discussionPoints: string[] = [];
  if (candidate.discussionPoints !== undefined) {
    if (!Array.isArray(candidate.discussionPoints)) {
      return {
        ok: false,
        status: 400,
        code: "INVALID_PAYLOAD",
        error: "previousContextSummary.discussionPoints must be an array.",
      };
    }

    if (candidate.discussionPoints.length > MAX_DISCUSSION_POINTS) {
      return {
        ok: false,
        status: 400,
        code: "PAYLOAD_TOO_LARGE",
        error: `previousContextSummary.discussionPoints exceeds ${MAX_DISCUSSION_POINTS} items.`,
      };
    }

    for (const point of candidate.discussionPoints) {
      if (typeof point !== "string" || !point.trim()) {
        return {
          ok: false,
          status: 400,
          code: "INVALID_PAYLOAD",
          error:
            "Each item in previousContextSummary.discussionPoints must be a non-empty string.",
        };
      }
      const trimmedPoint = point.trim();
      if (trimmedPoint.length > MAX_DISCUSSION_POINT_LENGTH) {
        return {
          ok: false,
          status: 400,
          code: "PAYLOAD_TOO_LARGE",
          error: `Each discussion point must be at most ${MAX_DISCUSSION_POINT_LENGTH} characters.`,
        };
      }
      discussionPoints.push(trimmedPoint);
    }
  }

  return {
    ok: true,
    value: {
      currentTopic,
      summaryLine,
      discussionPoints,
    },
  };
}

function validateAcousticMetadataStrict(
  raw: unknown,
  label: string,
): ValidationResult<UtteranceAcousticMetadata | undefined> {
  if (raw === undefined || raw === null) {
    return { ok: true, value: undefined };
  }
  if (typeof raw !== "object" || Array.isArray(raw)) {
    return {
      ok: false,
      status: 400,
      code: "INVALID_PAYLOAD",
      error: `${label}.acousticMetadata must be a JSON object when provided.`,
    };
  }

  const meta = raw as Record<string, unknown>;
  if (
    typeof meta.wordCount !== "number" ||
    !Number.isFinite(meta.wordCount) ||
    meta.wordCount < 0 ||
    meta.wordCount > 500
  ) {
    return {
      ok: false,
      status: 400,
      code: "INVALID_PAYLOAD",
      error: `${label}.acousticMetadata.wordCount must be a finite number between 0 and 500.`,
    };
  }

  const checkRange = (
    val: unknown,
    field: string,
    min: number,
    max: number,
  ): ValidationResult<number | undefined> => {
    if (val === undefined) return { ok: true, value: undefined };
    if (typeof val !== "number" || !Number.isFinite(val) || val < min || val > max) {
      return {
        ok: false,
        status: 400,
        code: "INVALID_PAYLOAD",
        error: `${label}.acousticMetadata.${field} must be between ${min} and ${max}.`,
      };
    }
    return { ok: true, value: val };
  };

  const durationRes = checkRange(meta.durationMs, "durationMs", 0, 300000);
  if (!durationRes.ok) return durationRes;
  const avgRes = checkRange(meta.avgWordConfidence, "avgWordConfidence", 0, 1);
  if (!avgRes.ok) return avgRes;
  const minRes = checkRange(meta.minWordConfidence, "minWordConfidence", 0, 1);
  if (!minRes.ok) return minRes;
  const eotRes = checkRange(meta.endOfTurnConfidence, "endOfTurnConfidence", 0, 1);
  if (!eotRes.ok) return eotRes;

  let lowConfidenceWords: string[] | undefined;
  if (meta.lowConfidenceWords !== undefined) {
    if (!Array.isArray(meta.lowConfidenceWords) || meta.lowConfidenceWords.length > 16) {
      return {
        ok: false,
        status: 400,
        code: "INVALID_PAYLOAD",
        error: `${label}.acousticMetadata.lowConfidenceWords must be an array of at most 16 strings.`,
      };
    }
    lowConfidenceWords = [];
    for (const w of meta.lowConfidenceWords) {
      if (typeof w !== "string" || !w.trim() || w.length > 64) {
        return {
          ok: false,
          status: 400,
          code: "INVALID_PAYLOAD",
          error: `${label}.acousticMetadata.lowConfidenceWords entries must be non-empty strings (max 64 chars).`,
        };
      }
      lowConfidenceWords.push(w.trim());
    }
  }

  let words: UtteranceWordTiming[] | undefined;
  if (meta.words !== undefined) {
    if (!Array.isArray(meta.words) || meta.words.length > 64) {
      return {
        ok: false,
        status: 400,
        code: "INVALID_PAYLOAD",
        error: `${label}.acousticMetadata.words must be an array of at most 64 word timings.`,
      };
    }
    words = [];
    for (const item of meta.words) {
      if (!item || typeof item !== "object" || Array.isArray(item)) {
        return {
          ok: false,
          status: 400,
          code: "INVALID_PAYLOAD",
          error: `${label}.acousticMetadata.words entries must be objects.`,
        };
      }
      const w = item as Record<string, unknown>;
      if (
        typeof w.text !== "string" ||
        !w.text.trim() ||
        w.text.length > 64 ||
        typeof w.startMs !== "number" ||
        !Number.isFinite(w.startMs) ||
        w.startMs < 0 ||
        typeof w.endMs !== "number" ||
        !Number.isFinite(w.endMs) ||
        w.endMs < w.startMs ||
        typeof w.confidence !== "number" ||
        !Number.isFinite(w.confidence) ||
        w.confidence < 0 ||
        w.confidence > 1
      ) {
        return {
          ok: false,
          status: 400,
          code: "INVALID_PAYLOAD",
          error: `${label}.acousticMetadata.words contains invalid word timing fields.`,
        };
      }
      words.push({
        text: w.text.trim(),
        startMs: w.startMs,
        endMs: w.endMs,
        confidence: w.confidence,
      });
    }
  }

  return {
    ok: true,
    value: {
      wordCount: Math.round(meta.wordCount),
      ...(durationRes.value !== undefined ? { durationMs: durationRes.value } : {}),
      ...(avgRes.value !== undefined ? { avgWordConfidence: avgRes.value } : {}),
      ...(minRes.value !== undefined ? { minWordConfidence: minRes.value } : {}),
      ...(eotRes.value !== undefined ? { endOfTurnConfidence: eotRes.value } : {}),
      ...(lowConfidenceWords && lowConfidenceWords.length > 0 ? { lowConfidenceWords } : {}),
      ...(words && words.length > 0 ? { words } : {}),
    },
  };
}

function validateTurnStrict(
  raw: unknown,
  label: string,
): ValidationResult<ConversationTurn> {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    return {
      ok: false,
      status: 400,
      code: "INVALID_PAYLOAD",
      error: `${label} must be a valid conversation turn object.`,
    };
  }

  const candidate = raw as Record<string, unknown>;
  if (
    typeof candidate.turnKey !== "string" ||
    !candidate.turnKey.trim() ||
    (candidate.role !== "speaker" && candidate.role !== "user") ||
    typeof candidate.text !== "string" ||
    !candidate.text.trim() ||
    typeof candidate.timestamp !== "string" ||
    typeof candidate.isFinal !== "boolean"
  ) {
    return {
      ok: false,
      status: 400,
      code: "INVALID_PAYLOAD",
      error: `${label} contains missing or invalid conversation turn fields.`,
    };
  }

  if (!candidate.isFinal) {
    return {
      ok: false,
      status: 400,
      code: "FINAL_UTTERANCE_REQUIRED",
      error: `${label} must be finalized (isFinal: true).`,
    };
  }

  const turnKey = candidate.turnKey.trim();
  const text = candidate.text.trim();
  const timestamp = candidate.timestamp.trim();

  if (turnKey.length > MAX_TURN_KEY_LENGTH) {
    return {
      ok: false,
      status: 400,
      code: "PAYLOAD_TOO_LARGE",
      error: `${label}.turnKey exceeds ${MAX_TURN_KEY_LENGTH} characters.`,
    };
  }

  if (text.length > MAX_TURN_TEXT_LENGTH) {
    return {
      ok: false,
      status: 400,
      code: "PAYLOAD_TOO_LARGE",
      error: `${label}.text exceeds ${MAX_TURN_TEXT_LENGTH} characters.`,
    };
  }

  if (timestamp.length > MAX_TIMESTAMP_LENGTH) {
    return {
      ok: false,
      status: 400,
      code: "PAYLOAD_TOO_LARGE",
      error: `${label}.timestamp exceeds ${MAX_TIMESTAMP_LENGTH} characters.`,
    };
  }

  const acousticResult = validateAcousticMetadataStrict(
    candidate.acousticMetadata,
    label,
  );
  if (!acousticResult.ok) {
    return acousticResult;
  }

  return {
    ok: true,
    value: {
      turnKey,
      role: candidate.role,
      text,
      timestamp,
      isFinal: true,
      ...(acousticResult.value ? { acousticMetadata: acousticResult.value } : {}),
    },
  };
}

const MAX_PHONETIC_IPA_LENGTH = 1200;
const MAX_PHONETIC_TOKEN_COUNT = 600;
const MAX_PHONETIC_SOURCE_LENGTH = 120;
const MAX_PHONETIC_NOTE_LENGTH = 300;
const MAX_UTTERANCE_IDS = 24;
const MAX_UTTERANCE_ID_LENGTH = 80;

function validatePhoneticEvidenceStrict(
  raw: unknown,
): ValidationResult<PhoneticEvidence | undefined> {
  if (raw === undefined || raw === null) {
    return { ok: true, value: undefined };
  }

  if (typeof raw !== "object" || Array.isArray(raw)) {
    return {
      ok: false,
      status: 400,
      code: "INVALID_PAYLOAD",
      error: "phoneticEvidence must be a JSON object when provided.",
    };
  }

  const candidate = raw as Record<string, unknown>;
  if (
    typeof candidate.ipaSequence !== "string" ||
    !candidate.ipaSequence.trim()
  ) {
    return {
      ok: false,
      status: 400,
      code: "INVALID_PAYLOAD",
      error: "phoneticEvidence.ipaSequence must be a non-empty string.",
    };
  }
  const ipaSequence = candidate.ipaSequence.trim();
  if (ipaSequence.length > MAX_PHONETIC_IPA_LENGTH) {
    return {
      ok: false,
      status: 400,
      code: "PAYLOAD_TOO_LARGE",
      error: `phoneticEvidence.ipaSequence exceeds ${MAX_PHONETIC_IPA_LENGTH} characters.`,
    };
  }

  if (
    typeof candidate.tokenCount !== "number" ||
    !Number.isInteger(candidate.tokenCount) ||
    candidate.tokenCount < 1 ||
    candidate.tokenCount > MAX_PHONETIC_TOKEN_COUNT
  ) {
    return {
      ok: false,
      status: 400,
      code: "INVALID_PAYLOAD",
      error: `phoneticEvidence.tokenCount must be an integer between 1 and ${MAX_PHONETIC_TOKEN_COUNT}.`,
    };
  }

  if (
    typeof candidate.sampleDurationMs !== "number" ||
    !Number.isFinite(candidate.sampleDurationMs) ||
    candidate.sampleDurationMs <= 0 ||
    candidate.sampleDurationMs > 15000
  ) {
    return {
      ok: false,
      status: 400,
      code: "INVALID_PAYLOAD",
      error: "phoneticEvidence.sampleDurationMs must be between 1 and 15000.",
    };
  }

  if (typeof candidate.truncated !== "boolean") {
    return {
      ok: false,
      status: 400,
      code: "INVALID_PAYLOAD",
      error: "phoneticEvidence.truncated must be a boolean.",
    };
  }

  if (typeof candidate.source !== "string" || !candidate.source.trim()) {
    return {
      ok: false,
      status: 400,
      code: "INVALID_PAYLOAD",
      error: "phoneticEvidence.source must be a non-empty string.",
    };
  }
  const source = candidate.source.trim();
  if (source.length > MAX_PHONETIC_SOURCE_LENGTH) {
    return {
      ok: false,
      status: 400,
      code: "PAYLOAD_TOO_LARGE",
      error: `phoneticEvidence.source exceeds ${MAX_PHONETIC_SOURCE_LENGTH} characters.`,
    };
  }

  if (
    typeof candidate.confidenceNote !== "string" ||
    !candidate.confidenceNote.trim()
  ) {
    return {
      ok: false,
      status: 400,
      code: "INVALID_PAYLOAD",
      error: "phoneticEvidence.confidenceNote must be a non-empty string.",
    };
  }
  const confidenceNote = candidate.confidenceNote.trim();
  if (confidenceNote.length > MAX_PHONETIC_NOTE_LENGTH) {
    return {
      ok: false,
      status: 400,
      code: "PAYLOAD_TOO_LARGE",
      error: `phoneticEvidence.confidenceNote exceeds ${MAX_PHONETIC_NOTE_LENGTH} characters.`,
    };
  }

  return {
    ok: true,
    value: {
      ipaSequence,
      tokenCount: candidate.tokenCount,
      sampleDurationMs: Math.round(candidate.sampleDurationMs),
      truncated: candidate.truncated,
      source,
      confidenceNote,
    },
  };
}

export function validateSuggestionPayload(
  rawBody: unknown,
): ValidationResult<SuggestionRequestPayload> {
  if (!rawBody || typeof rawBody !== "object" || Array.isArray(rawBody)) {
    return {
      ok: false,
      status: 400,
      code: "INVALID_PAYLOAD",
      error: "Request body must be a JSON object.",
    };
  }

  const body = rawBody as Record<string, unknown>;

  const latestResult = validateTurnStrict(
    body.latestFinalUtterance,
    "latestFinalUtterance",
  );
  if (!latestResult.ok) {
    return latestResult;
  }

  const history: ConversationTurn[] = [];
  if (body.history !== undefined) {
    if (!Array.isArray(body.history)) {
      return {
        ok: false,
        status: 400,
        code: "INVALID_PAYLOAD",
        error: "history must be an array of finalized conversation turns.",
      };
    }

    if (body.history.length > MAX_HISTORY_TURNS) {
      return {
        ok: false,
        status: 400,
        code: "PAYLOAD_TOO_LARGE",
        error: `history exceeds the maximum of ${MAX_HISTORY_TURNS} turns.`,
      };
    }

    for (let i = 0; i < body.history.length; i += 1) {
      const turnResult = validateTurnStrict(body.history[i], `history[${i}]`);
      if (!turnResult.ok) {
        return turnResult;
      }
      history.push(turnResult.value);
    }
  }

  let activePartialText: string | undefined;
  if (body.activePartialText !== undefined) {
    if (typeof body.activePartialText !== "string") {
      return {
        ok: false,
        status: 400,
        code: "INVALID_PAYLOAD",
        error: "activePartialText must be a string.",
      };
    }
    const trimmedPartial = body.activePartialText.trim();
    if (trimmedPartial.length > MAX_ACTIVE_PARTIAL_LENGTH) {
      return {
        ok: false,
        status: 400,
        code: "PAYLOAD_TOO_LARGE",
        error: `activePartialText exceeds ${MAX_ACTIVE_PARTIAL_LENGTH} characters.`,
      };
    }
    if (trimmedPartial.length > 0) {
      activePartialText = trimmedPartial;
    }
  }

  const summaryResult = validateContextSummaryStrict(
    body.previousContextSummary,
  );
  if (!summaryResult.ok) {
    return summaryResult;
  }

  let mode: SuggestionMode = "reply";
  if (body.mode !== undefined) {
    if (body.mode !== "reconstruct" && body.mode !== "reply") {
      return {
        ok: false,
        status: 400,
        code: "INVALID_PAYLOAD",
        error: 'mode must be either "reconstruct" or "reply" when provided.',
      };
    }
    mode = body.mode;
  }

  if (
    body.forceSuggest !== undefined &&
    typeof body.forceSuggest !== "boolean"
  ) {
    return {
      ok: false,
      status: 400,
      code: "INVALID_PAYLOAD",
      error: "forceSuggest must be a boolean.",
    };
  }

  const phoneticResult = validatePhoneticEvidenceStrict(body.phoneticEvidence);
  if (!phoneticResult.ok) {
    return phoneticResult;
  }

  return {
    ok: true,
    value: {
      mode,
      history,
      latestFinalUtterance: latestResult.value,
      activePartialText,
      previousContextSummary: summaryResult.value,
      forceSuggest: body.forceSuggest === true,
      ...(mode === "reconstruct" && phoneticResult.value
        ? { phoneticEvidence: phoneticResult.value }
        : {}),
    },
  };
}

export function toProxySafeSuggestionErrorStatus(status: number): number {
  return status === 502 || status === 503 || status === 504 ? 500 : status;
}

export interface CreateApiAppOptions {
  suggestionGenerator?: typeof generateContextSuggestions;
  phonemeService?: PhonemeService;
  wellknownService?: WellknownDiscoveryService;
}

export function createApiApp(options?: CreateApiAppOptions): express.Express {
  const suggestionGenerator =
    options?.suggestionGenerator ?? generateContextSuggestions;
  const resolvePhonemeService = () =>
    options?.phonemeService ?? getSharedPhonemeService();
  const resolveWellknownService = () =>
    options?.wellknownService ?? getSharedWellknownDiscoveryService();
  const app = express();
  app.disable("x-powered-by");
  app.use(express.json({ limit: "100kb" }));

  app.use(
    (
      err: unknown,
      _req: express.Request,
      res: express.Response,
      next: express.NextFunction,
    ) => {
      const bodyErr = err as { type?: string; status?: number };
      if (
        bodyErr?.type === "entity.parse.failed" ||
        (err instanceof SyntaxError && bodyErr?.status === 400)
      ) {
        res.setHeader("Cache-Control", "no-store");
        res.status(400).json({
          error: "Malformed JSON in request body.",
          code: "MALFORMED_JSON",
        });
        return;
      }

      if (bodyErr?.type === "entity.too.large" || bodyErr?.status === 413) {
        res.setHeader("Cache-Control", "no-store");
        res.status(413).json({
          error: "Request payload exceeds the maximum allowed size.",
          code: "PAYLOAD_TOO_LARGE",
        });
        return;
      }

      next(err);
    },
  );

  app.get("/api/health", (_req, res) => {
    res.setHeader("Cache-Control", "no-store");
    res.json({
      ok: true,
      serverBootId: SERVER_BOOT_ID,
      startedAt: SERVER_STARTED_AT,
      mode: process.env.NODE_ENV || "development",
    });
  });

  app.post("/api/streaming-token", async (_req, res) => {
    const apiKey = process.env.ASSEMBLYAI_API_KEY?.trim();

    if (!apiKey) {
      res.status(503).json({
        error:
          "ASSEMBLYAI_API_KEY is not configured on the server. Add it to your environment secrets.",
        code: "AUTH_CONFIG_MISSING",
      });
      return;
    }

    try {
      const client = new AssemblyAI({ apiKey });
      const token = await client.streaming.createTemporaryToken({
        expires_in_seconds: TOKEN_TTL_SECONDS,
        max_session_duration_seconds: MAX_SESSION_DURATION_SECONDS,
      });

      res.setHeader("Cache-Control", "no-store");
      res.json({
        token,
        expiresInSeconds: TOKEN_TTL_SECONDS,
      });
    } catch (error) {
      const rawMessage =
        error instanceof Error ? error.message : "Unknown error";
      const classified = classifyAssemblyAIError(rawMessage);
      res.setHeader("Cache-Control", "no-store");
      res.status(classified.status).json({
        error: classified.userMessage,
        code: classified.code,
      });
    }
  });

  app.post(
    "/api/phonemes",
    express.raw({
      type: "application/octet-stream",
      limit: "512kb",
    }),
    async (req, res) => {
      res.setHeader("Cache-Control", "no-store");

      if (!req.is("application/octet-stream")) {
        res.status(415).json({
          error: "Content-Type must be application/octet-stream.",
          code: "UNSUPPORTED_MEDIA_TYPE",
        });
        return;
      }

      const rawTurnKey = req.header("x-turn-key");
      const turnKey = typeof rawTurnKey === "string" ? rawTurnKey.trim() : "";
      if (!turnKey) {
        res.status(400).json({
          error: "X-Turn-Key header is required.",
          code: "INVALID_REQUEST_ID",
        });
        return;
      }
      if (turnKey.length > MAX_TURN_KEY_LENGTH) {
        res.status(400).json({
          error: `X-Turn-Key exceeds ${MAX_TURN_KEY_LENGTH} characters.`,
          code: "PAYLOAD_TOO_LARGE",
        });
        return;
      }

      const rawUtteranceIds = req.header("x-utterance-ids");
      const utteranceIds: string[] = [];
      if (rawUtteranceIds !== undefined) {
        const parts = rawUtteranceIds
          .split(",")
          .map((item) => item.trim())
          .filter(Boolean);
        if (parts.length > MAX_UTTERANCE_IDS) {
          res.status(400).json({
            error: `X-Utterance-Ids exceeds ${MAX_UTTERANCE_IDS} entries.`,
            code: "PAYLOAD_TOO_LARGE",
          });
          return;
        }
        for (const id of parts) {
          if (id.length > MAX_UTTERANCE_ID_LENGTH) {
            res.status(400).json({
              error: `Utterance ID exceeds ${MAX_UTTERANCE_ID_LENGTH} characters.`,
              code: "PAYLOAD_TOO_LARGE",
            });
            return;
          }
          utteranceIds.push(id);
        }
      }

      const rawSampleRate = req.header("x-audio-sample-rate");
      const parsedSampleRate =
        typeof rawSampleRate === "string" ? Number(rawSampleRate.trim()) : NaN;
      if (
        !Number.isInteger(parsedSampleRate) ||
        parsedSampleRate !== PHONEME_SAMPLE_RATE
      ) {
        res.status(400).json({
          error: `X-Audio-Sample-Rate header must be ${PHONEME_SAMPLE_RATE}.`,
          code: "INVALID_SAMPLE_RATE",
        });
        return;
      }

      const rawTruncated = req.header("x-audio-truncated");
      const normalizedTruncated =
        typeof rawTruncated === "string" ? rawTruncated.trim().toLowerCase() : "";
      if (normalizedTruncated !== "true" && normalizedTruncated !== "false") {
        res.status(400).json({
          error: 'X-Audio-Truncated header must be "true" or "false".',
          code: "INVALID_TRUNCATION_METADATA",
        });
        return;
      }
      const truncated = normalizedTruncated === "true";

      const rawTimeout = req.header("x-phoneme-timeout-ms");
      let timeoutMs = DEFAULT_PHONEME_TIMEOUT_MS;
      if (rawTimeout !== undefined) {
        const parsedTimeout = Number(rawTimeout.trim());
        if (!Number.isFinite(parsedTimeout) || parsedTimeout <= 0) {
          res.status(400).json({
            error: "X-Phoneme-Timeout-Ms must be a positive number.",
            code: "INVALID_PAYLOAD",
          });
          return;
        }
        timeoutMs = Math.min(
          DEFAULT_PHONEME_TIMEOUT_MS,
          Math.max(50, Math.round(parsedTimeout)),
        );
      }

      const pcmBody = Buffer.isBuffer(req.body) ? req.body : Buffer.alloc(0);
      const pcmValidation = validatePcm16Audio(pcmBody, parsedSampleRate);
      if (!pcmValidation.ok) {
        res.status(pcmValidation.status).json({
          error: pcmValidation.error,
          code: pcmValidation.code,
        });
        return;
      }

      if (pcmBody.byteLength > MAX_PHONEME_BYTES) {
        res.status(400).json({
          error: "Audio exceeds maximum 15-second duration.",
          code: "AUDIO_TOO_LONG",
        });
        return;
      }

      const abortController = new AbortController();
      let responseCompleted = false;

      const cleanupDisconnectListeners = () => {
        res.off("finish", onResponseFinish);
        res.off("close", onResponseClose);
        req.off("aborted", onRequestAborted);
      };

      const abortIfIncomplete = () => {
        if (
          responseCompleted ||
          res.writableFinished ||
          res.writableEnded ||
          abortController.signal.aborted
        ) {
          return;
        }
        abortController.abort(new Error("Client disconnected"));
      };

      function onResponseFinish() {
        responseCompleted = true;
        cleanupDisconnectListeners();
      }

      function onResponseClose() {
        abortIfIncomplete();
        cleanupDisconnectListeners();
      }

      function onRequestAborted() {
        abortIfIncomplete();
        cleanupDisconnectListeners();
      }

      res.once("finish", onResponseFinish);
      res.once("close", onResponseClose);
      req.once("aborted", onRequestAborted);

      if (res.destroyed || req.destroyed) {
        abortIfIncomplete();
        cleanupDisconnectListeners();
        return;
      }

      try {
        const result = await resolvePhonemeService().analyzePcm(pcmBody, {
          sampleRate: parsedSampleRate,
          truncated,
          timeoutMs,
          signal: abortController.signal,
        });

        if (
          abortController.signal.aborted ||
          res.destroyed ||
          res.writableEnded
        ) {
          return;
        }

        responseCompleted = true;
        cleanupDisconnectListeners();

        if (!result.ok) {
          res.status(result.status).json({
            error: result.error,
            code: result.code,
          });
          return;
        }

        if (!result.available) {
          res.json({
            available: false,
            reason: result.reason,
            turnKey,
            utteranceIds,
            sampleDurationMs: result.sampleDurationMs,
            truncated: result.truncated,
            inferenceMs: result.inferenceMs,
            phoneticEvidence: null,
          });
          return;
        }

        res.json({
          available: true,
          turnKey,
          utteranceIds,
          inferenceMs: result.inferenceMs,
          phoneticEvidence: result.phoneticEvidence,
        });
      } finally {
        cleanupDisconnectListeners();
      }
    },
  );

  app.post("/api/suggestions", async (req, res) => {
    res.setHeader("Cache-Control", "no-store");

    const validation = validateSuggestionPayload(req.body);
    if (!validation.ok) {
      res.status(validation.status).json({
        error: validation.error,
        code: validation.code,
      });
      return;
    }

    const geminiApiKey = process.env.GEMINI_API_KEY?.trim();
    if (!geminiApiKey) {
      res.status(toProxySafeSuggestionErrorStatus(503)).json({
        error:
          "GEMINI_API_KEY is not configured on the server. Add it in Settings > Secrets.",
        code: "GEMINI_CONFIG_MISSING",
      });
      return;
    }

    const requestAbortController = new AbortController();
    let responseCompleted = false;

    const cleanupDisconnectListeners = () => {
      res.off("finish", onResponseFinish);
      res.off("close", onResponseClose);
      req.off("aborted", onRequestAborted);
    };

    const abortIfIncomplete = () => {
      if (
        responseCompleted ||
        res.writableFinished ||
        res.writableEnded ||
        requestAbortController.signal.aborted
      ) {
        return;
      }
      requestAbortController.abort(new Error("Client disconnected"));
    };

    function onResponseFinish() {
      responseCompleted = true;
      cleanupDisconnectListeners();
    }

    function onResponseClose() {
      abortIfIncomplete();
      cleanupDisconnectListeners();
    }

    function onRequestAborted() {
      abortIfIncomplete();
      cleanupDisconnectListeners();
    }

    res.once("finish", onResponseFinish);
    res.once("close", onResponseClose);
    req.once("aborted", onRequestAborted);

    if (res.destroyed || req.destroyed) {
      abortIfIncomplete();
      cleanupDisconnectListeners();
      return;
    }

    try {
      const result = await suggestionGenerator(
        geminiApiKey,
        validation.value,
        { signal: requestAbortController.signal },
      );

      if (
        requestAbortController.signal.aborted ||
        res.destroyed ||
        res.writableEnded
      ) {
        return;
      }

      responseCompleted = true;
      cleanupDisconnectListeners();
      res.json(result);
    } catch (error) {
      if (
        requestAbortController.signal.aborted ||
        (error instanceof SuggestionServiceError &&
          error.code === "GEMINI_REQUEST_CANCELLED")
      ) {
        if (!res.headersSent && !res.writableEnded && !res.destroyed) {
          responseCompleted = true;
          cleanupDisconnectListeners();
          res.status(499).json({
            error: "The suggestion request was cancelled.",
            code: "GEMINI_REQUEST_CANCELLED",
          });
        }
        return;
      }

      if (res.headersSent || res.writableEnded || res.destroyed) {
        return;
      }

      if (error instanceof SuggestionServiceError) {
        const responseStatus = toProxySafeSuggestionErrorStatus(error.status);
        console.error("[POST /api/suggestions]", {
          code: error.code,
          upstreamStatus: error.status,
          responseStatus,
          message: error.message,
        });
        responseCompleted = true;
        cleanupDisconnectListeners();
        res.status(responseStatus).json({
          error: error.message,
          code: error.code,
        });
        return;
      }

      const rawMessage =
        error instanceof Error ? error.message : "Unknown Gemini error";
      const classified = classifyGeminiError(rawMessage);
      const responseStatus = toProxySafeSuggestionErrorStatus(classified.status);
      console.error("[POST /api/suggestions] unexpected failure", {
        code: classified.code,
        upstreamStatus: classified.status,
        responseStatus,
        errorName: error instanceof Error ? error.name : typeof error,
      });
      responseCompleted = true;
      cleanupDisconnectListeners();
      res.status(responseStatus).json({
        error: classified.userMessage,
        code: classified.code,
      });
    } finally {
      cleanupDisconnectListeners();
    }
  });

  app.post("/api/discover-tools", async (req, res) => {
    res.setHeader("Cache-Control", "no-store");

    const validation = validateDiscoverToolsPayload(req.body);
    if (!validation.ok) {
      res.status(validation.status).json({
        error: validation.error,
        code: validation.code,
      });
      return;
    }

    const abortController = new AbortController();
    let responseCompleted = false;

    const cleanupDisconnectListeners = () => {
      res.off("finish", onResponseFinish);
      res.off("close", onResponseClose);
      req.off("aborted", onRequestAborted);
    };

    const abortIfIncomplete = () => {
      if (
        responseCompleted ||
        res.writableFinished ||
        res.writableEnded ||
        abortController.signal.aborted
      ) {
        return;
      }
      abortController.abort(new Error("Client disconnected"));
    };

    function onResponseFinish() {
      responseCompleted = true;
      cleanupDisconnectListeners();
    }

    function onResponseClose() {
      abortIfIncomplete();
      cleanupDisconnectListeners();
    }

    function onRequestAborted() {
      abortIfIncomplete();
      cleanupDisconnectListeners();
    }

    res.once("finish", onResponseFinish);
    res.once("close", onResponseClose);
    req.once("aborted", onRequestAborted);

    try {
      const result = await resolveWellknownService().discoverTools(
        validation.value,
        abortController.signal,
      );

      if (
        abortController.signal.aborted ||
        res.destroyed ||
        res.writableEnded
      ) {
        return;
      }

      responseCompleted = true;
      cleanupDisconnectListeners();
      res.json(result);
    } catch (error) {
      if (res.headersSent || res.writableEnded || res.destroyed) {
        return;
      }

      responseCompleted = true;
      cleanupDisconnectListeners();

      if (error instanceof WellknownServiceError) {
        const responseStatus = toProxySafeSuggestionErrorStatus(error.status);
        res.status(responseStatus).json({
          error: error.message,
          code: error.code,
        });
        return;
      }

      res.status(500).json({
        error: "Unable to complete Wellknown tool discovery right now.",
        code: "WELLKNOWN_DISCOVERY_FAILED",
      });
    } finally {
      cleanupDisconnectListeners();
    }
  });

  app.use("/api", (_req, res) => {
    res.setHeader("Cache-Control", "no-store");
    res.status(404).json({
      error: "API endpoint not found.",
      code: "API_NOT_FOUND",
    });
  });

  app.use(
    "/api",
    (
      err: unknown,
      _req: express.Request,
      res: express.Response,
      _next: express.NextFunction,
    ) => {
      if (res.headersSent) return;
      const errObj = err as { status?: number; name?: string; message?: string };
      const status =
        typeof errObj?.status === "number" &&
        errObj.status >= 400 &&
        errObj.status < 600
          ? errObj.status
          : 500;
      console.error("[/api error middleware]", {
        status,
        name: errObj?.name ?? "Error",
      });
      res.setHeader("Cache-Control", "no-store");
      res.status(status).json({
        error: "The server encountered an unexpected error handling this API request.",
        code: "API_INTERNAL_ERROR",
      });
    },
  );

  return app;
}

async function startServer() {
  const app = createApiApp();

  if (process.env.NODE_ENV !== "production") {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, "dist");
    app.use(express.static(distDir));
    app.get("*", (_req, res) => {
      res.sendFile(path.join(distDir, "index.html"));
    });
  }

  const server = app.listen(PORT, "0.0.0.0", () => {
    console.log(`NeuroTalk server listening on http://localhost:${PORT}`);
  });

  let shutdownStarted = false;
  const shutdownGracefully = async (signal?: string) => {
    if (shutdownStarted) return;
    shutdownStarted = true;
    await getSharedPhonemeService().shutdown();
    if (signal) {
      server.close(() => {
        process.exit(0);
      });
      const forceExitTimer = setTimeout(() => {
        process.exit(0);
      }, 2000);
      forceExitTimer.unref?.();
    }
  };

  server.on("close", () => {
    void shutdownGracefully();
  });

  process.once("SIGINT", () => {
    void shutdownGracefully("SIGINT");
  });
  process.once("SIGTERM", () => {
    void shutdownGracefully("SIGTERM");
  });
}

const isMainModule =
  Boolean(process.argv[1]) && path.resolve(process.argv[1]) === __filename;

if (isMainModule) {
  startServer().catch((err) => {
    console.error("Failed to start NeuroTalk server:", err);
    process.exit(1);
  });
}
