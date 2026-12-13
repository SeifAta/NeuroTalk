import { GoogleGenAI, ThinkingLevel, Type } from "@google/genai";
import type {
  ConversationContextSummary,
  ConversationTurn,
  OpportunityDecision,
  PhoneticEvidence,
  ReconstructionCandidateKind,
  ReconstructionUncertaintyLevel,
  SuggestedResponse,
  SuggestionApiResponse,
  SuggestionMode,
  SuggestionRequestPayload,
} from "../src/types/suggestions.ts";

export const GEMINI_MODEL = "gemini-3.5-flash-lite";
export const FALLBACK_GEMINI_MODEL = "gemini-4-hydrogen";
export const TOTAL_SUGGESTION_BUDGET_MS = 20000;
export const PER_ATTEMPT_TIMEOUT_MS = 10000;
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
  candidateKind?: unknown;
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
  uncertaintyLevel?: unknown;
  uncertaintyReason?: unknown;
  requiresClarification?: unknown;
  clarificationPrompt?: unknown;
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

export interface SoftWordCountBounds {
  asrWordCount: number;
  softMinWords: number;
  softMaxWords: number;
  hardRejectMaxWords: number;
  durationMs?: number;
}

export interface CandidateAcousticFit {
  candidateWordCount: number;
  candidateSentenceCount: number;
  fitsSoftBounds: boolean;
  severelyOverExpanded: boolean;
  preservesNegation: boolean;
  reliableAnchorCount: number;
  retainedReliableAnchorCount: number;
  reliableAnchorRetention: number;
  acousticCompatibilityScore: number;
}

const EXPLICIT_PREDICATE_NEGATION_RE =
  /\b(?:not|never|don't|doesn't|didn't|won't|wouldn't|can't|cannot|couldn't|shouldn't|isn't|aren't|wasn't|weren't|haven't|hasn't|hadn't|none|nothing|nobody|nowhere|neither|nor)\b|\bno\b(?!\s*,)/i;

function countTextWords(text: string): number {
  const cleaned = text.trim();
  if (!cleaned) return 0;
  return cleaned.split(/\s+/).filter(Boolean).length;
}

function countSentences(text: string): number {
  const parts = text
    .trim()
    .split(/[.!?]+/)
    .map((s) => s.trim())
    .filter(Boolean);
  return Math.max(1, parts.length);
}

const DANGLING_INCOMPLETE_END_RE =
  /\b(?:the|a|an|my|your|our|their|his|her|its|these|those|and|or|but|because|so|if|when|while|although|though|to|for|with|of|at|in|on|from|by|as|is|are|was|were|am|be|been|being|have|has|had|do|does|did|will|would|can|could|should|may|might|must|shall)$/i;

const UNCLOSED_SUBORDINATE_OPENER_RE =
  /^(?:when|while|if|because|although|though|since|before|after|until|unless)\b/i;

function isCompleteIntelligibleUtteranceForFallback(rawText: string): boolean {
  const trimmed = rawText.trim();
  if (!trimmed || /[-–—]$/.test(trimmed)) return false;

  const hasQuestionMark = /\?$/.test(trimmed);
  const noPunct = trimmed.replace(/[.!,?]+$/g, "").trim();
  if (!noPunct) return false;

  const words = noPunct.split(/\s+/).filter(Boolean);
  if (words.length < 3) return false;
  if (words.length === 3 && !hasQuestionMark) return false;

  if (DANGLING_INCOMPLETE_END_RE.test(noPunct)) {
    return false;
  }

  if (
    UNCLOSED_SUBORDINATE_OPENER_RE.test(noPunct) &&
    !/,\s*\S+/.test(trimmed) &&
    words.length <= 8
  ) {
    return false;
  }

  return true;
}

/**
 * Derives soft, duration-aware plausible word-count bounds from the verbatim
 * ASR transcript and genuine AssemblyAI timing metadata (when available).
 * Allows natural telegraphic repair (e.g., "Pain left." -> "I have pain on my left side.")
 * while rejecting runaway multi-sentence expansions.
 */
export function deriveSoftWordCountBounds(
  utterance: Pick<ConversationTurn, "text" | "acousticMetadata">,
): SoftWordCountBounds {
  const asrWordCount = Math.max(1, countTextWords(utterance.text));
  const softMinWords = Math.max(1, Math.floor(asrWordCount * 0.45));
  const baseSoftMax = Math.max(
    asrWordCount + 6,
    Math.ceil(asrWordCount * 2.5) + 3,
  );

  const durationMs = utterance.acousticMetadata?.durationMs;
  let softMaxWords = baseSoftMax;
  if (typeof durationMs === "number" && Number.isFinite(durationMs) && durationMs > 0) {
    const durationDerivedMax = Math.max(
      asrWordCount + 5,
      Math.ceil((durationMs / 1000) * 5.0) + 4,
    );
    softMaxWords = Math.min(
      baseSoftMax,
      Math.max(asrWordCount + 5, durationDerivedMax),
    );
  }

  return {
    asrWordCount,
    softMinWords,
    softMaxWords,
    hardRejectMaxWords: softMaxWords + 4,
    ...(typeof durationMs === "number" && Number.isFinite(durationMs)
      ? { durationMs }
      : {}),
  };
}

const UNREQUESTED_POLITENESS_PHRASES = [
  "would like",
  "i'd like",
  "could i",
  "may i",
  "can i have",
  "if you don't mind",
  "thank you",
];

const RELIABLE_WORD_CONFIDENCE_THRESHOLD = 0.75;
const NOTABLE_PAUSE_GAP_MS = 350;

const LIGHT_GRAMMATICAL_WORDS = new Set([
  "is",
  "are",
  "am",
  "was",
  "were",
  "be",
  "been",
  "being",
  "the",
  "a",
  "an",
]);

const CONTRACTION_EXPANSIONS: Record<string, string[]> = {
  "i'm": ["i", "am"],
  "you're": ["you", "are"],
  "we're": ["we", "are"],
  "they're": ["they", "are"],
  "he's": ["he", "is"],
  "she's": ["she", "is"],
  "it's": ["it", "is"],
  "that's": ["that", "is"],
  "there's": ["there", "is"],
  "what's": ["what", "is"],
  "who's": ["who", "is"],
  "i've": ["i", "have"],
  "you've": ["you", "have"],
  "we've": ["we", "have"],
  "they've": ["they", "have"],
  "i'll": ["i", "will"],
  "you'll": ["you", "will"],
  "we'll": ["we", "will"],
  "they'll": ["they", "will"],
  "i'd": ["i", "would"],
  "you'd": ["you", "would"],
  "don't": ["do", "not"],
  "doesn't": ["does", "not"],
  "didn't": ["did", "not"],
  "can't": ["can", "not"],
  cannot: ["can", "not"],
  "won't": ["will", "not"],
  "wouldn't": ["would", "not"],
  "couldn't": ["could", "not"],
  "shouldn't": ["should", "not"],
  "isn't": ["is", "not"],
  "aren't": ["are", "not"],
  "wasn't": ["was", "not"],
  "weren't": ["were", "not"],
  "haven't": ["have", "not"],
  "hasn't": ["has", "not"],
  "hadn't": ["had", "not"],
};

function tokenizeLowerWords(text: string): string[] {
  return text
    .replace(/’/g, "'")
    .toLowerCase()
    .replace(/[^a-z0-9'\s]/g, " ")
    .split(/\s+/)
    .filter(Boolean);
}

function expandNormalizedTokens(tokens: string[]): string[] {
  const expanded: string[] = [];
  for (const raw of tokens) {
    const cleaned = raw.replace(/^'+|'+$/g, "");
    if (!cleaned) continue;
    const mapped = CONTRACTION_EXPANSIONS[cleaned];
    if (mapped) {
      expanded.push(...mapped);
    } else {
      expanded.push(cleaned);
    }
  }
  return expanded;
}

function extractReliableAnchorTokens(
  utterance: Pick<ConversationTurn, "text" | "acousticMetadata">,
): string[] {
  const meta = utterance.acousticMetadata;
  if (!meta) return [];

  let reliableRawTokens: string[] = [];
  if (Array.isArray(meta.words) && meta.words.length > 0) {
    reliableRawTokens = meta.words
      .filter(
        (w) =>
          typeof w.confidence === "number" &&
          w.confidence >= RELIABLE_WORD_CONFIDENCE_THRESHOLD,
      )
      .flatMap((w) => tokenizeLowerWords(w.text));
  } else if (
    typeof meta.minWordConfidence === "number" &&
    meta.minWordConfidence >= RELIABLE_WORD_CONFIDENCE_THRESHOLD
  ) {
    const lowSet = new Set(
      (meta.lowConfidenceWords ?? []).flatMap((w) => tokenizeLowerWords(w)),
    );
    reliableRawTokens = tokenizeLowerWords(utterance.text).filter(
      (tok) => !lowSet.has(tok),
    );
  } else {
    return [];
  }

  return expandNormalizedTokens(reliableRawTokens).filter(
    (tok) => !LIGHT_GRAMMATICAL_WORDS.has(tok),
  );
}

function tokensMorphologicallyMatch(anchor: string, candidate: string): boolean {
  if (anchor === candidate) return true;
  if (anchor.length < 3 || candidate.length < 3) return false;
  const suffixes = ["s", "es", "ed", "d", "ing"];
  return (
    suffixes.some((s) => candidate === anchor + s) ||
    suffixes.some((s) => anchor === candidate + s)
  );
}

function countRetainedReliableAnchors(
  reliableAnchors: string[],
  candidateText: string,
): number {
  if (reliableAnchors.length === 0) return 0;
  const candidateTokens = expandNormalizedTokens(tokenizeLowerWords(candidateText));
  const used = new Array<boolean>(candidateTokens.length).fill(false);
  let retained = 0;

  for (const anchor of reliableAnchors) {
    const exactIdx = candidateTokens.findIndex(
      (tok, idx) => !used[idx] && tok === anchor,
    );
    if (exactIdx !== -1) {
      used[exactIdx] = true;
      retained += 1;
      continue;
    }
    const morphIdx = candidateTokens.findIndex(
      (tok, idx) => !used[idx] && tokensMorphologicallyMatch(anchor, tok),
    );
    if (morphIdx !== -1) {
      used[morphIdx] = true;
      retained += 1;
    }
  }

  return retained;
}

export function evaluateCandidateAcousticFit(
  candidateText: string,
  utterance: Pick<ConversationTurn, "text" | "acousticMetadata">,
  bounds?: SoftWordCountBounds,
): CandidateAcousticFit {
  const effectiveBounds = bounds ?? deriveSoftWordCountBounds(utterance);
  const candidateWordCount = countTextWords(candidateText);
  const candidateSentenceCount = countSentences(candidateText);

  const fitsSoftBounds =
    candidateWordCount >= effectiveBounds.softMinWords &&
    candidateWordCount <= effectiveBounds.softMaxWords;

  const singleShortAsrSentence =
    effectiveBounds.asrWordCount <= 10 && countSentences(utterance.text) === 1;
  const severelyOverExpanded =
    candidateWordCount > effectiveBounds.hardRejectMaxWords ||
    (singleShortAsrSentence && candidateSentenceCount >= 3);

  const asrHasNegation = EXPLICIT_PREDICATE_NEGATION_RE.test(utterance.text);
  const candidateHasNegation = EXPLICIT_PREDICATE_NEGATION_RE.test(candidateText);
  const hasUncertainWordEvidence = Boolean(
    utterance.acousticMetadata &&
      ((typeof utterance.acousticMetadata.minWordConfidence === "number" &&
        utterance.acousticMetadata.minWordConfidence <
          RELIABLE_WORD_CONFIDENCE_THRESHOLD) ||
        (utterance.acousticMetadata.lowConfidenceWords?.length ?? 0) > 0),
  );
  const preservesNegation = asrHasNegation
    ? candidateHasNegation
    : !candidateHasNegation || hasUncertainWordEvidence;

  const reliableAnchors = extractReliableAnchorTokens(utterance);
  const reliableAnchorCount = reliableAnchors.length;
  const retainedReliableAnchorCount = countRetainedReliableAnchors(
    reliableAnchors,
    candidateText,
  );
  const reliableAnchorRetention =
    reliableAnchorCount > 0
      ? Number((retainedReliableAnchorCount / reliableAnchorCount).toFixed(2))
      : 1;

  let score = 1.0;
  if (severelyOverExpanded) {
    score -= 0.65;
  } else if (!fitsSoftBounds) {
    const excess =
      candidateWordCount > effectiveBounds.softMaxWords
        ? candidateWordCount - effectiveBounds.softMaxWords
        : effectiveBounds.softMinWords - candidateWordCount;
    score -= Math.min(0.35, excess * 0.08);
  }
  if (!preservesNegation) {
    score -= 0.7;
  }

  // Penalize dropping or substituting words with relatively reliable ASR evidence
  // proportionally to the fraction of reliable anchor words lost.
  if (reliableAnchorCount > 0 && retainedReliableAnchorCount < reliableAnchorCount) {
    const missedRatio =
      (reliableAnchorCount - retainedReliableAnchorCount) / reliableAnchorCount;
    score -= missedRatio * 0.7;
  }

  // Prefer minimal repairs over unnecessary expansions or unrequested politeness padding
  // when already inside soft bounds (without rejecting valid morphological repairs).
  const extraWords = Math.max(0, candidateWordCount - effectiveBounds.asrWordCount);
  if (!severelyOverExpanded && fitsSoftBounds && extraWords > 0) {
    if (effectiveBounds.asrWordCount <= 4 && extraWords >= 2) {
      score -= Math.min(0.16, (extraWords - 1) * 0.04);
    } else if (extraWords >= 3) {
      score -= Math.min(0.12, (extraWords - 2) * 0.03);
    }

    const normalizedAsr = ` ${tokenizeLowerWords(utterance.text).join(" ")} `;
    const normalizedCand = ` ${tokenizeLowerWords(candidateText).join(" ")} `;
    const addedHedge = UNREQUESTED_POLITENESS_PHRASES.some(
      (phrase) =>
        normalizedCand.includes(` ${phrase} `) &&
        !normalizedAsr.includes(` ${phrase} `),
    );
    if (addedHedge) {
      score -= 0.12;
    }

    const addedPlease =
      normalizedCand.includes(" please ") &&
      !normalizedAsr.includes(" please ");
    if (addedPlease) {
      score -= 0.08;
    }
  }

  return {
    candidateWordCount,
    candidateSentenceCount,
    fitsSoftBounds,
    severelyOverExpanded,
    preservesNegation,
    reliableAnchorCount,
    retainedReliableAnchorCount,
    reliableAnchorRetention,
    acousticCompatibilityScore: Number(Math.max(0, Math.min(1, score)).toFixed(2)),
  };
}

export function formatAcousticEvidenceForPrompt(
  utterance: Pick<ConversationTurn, "text" | "acousticMetadata">,
  phoneticEvidence?: PhoneticEvidence,
): string {
  const bounds = deriveSoftWordCountBounds(utterance);
  const meta = utterance.acousticMetadata;

  const parts: string[] = [
    `ASR words=${bounds.asrWordCount}`,
    `soft_word_range=${bounds.softMinWords}-${bounds.softMaxWords}`,
  ];

  if (!meta) {
    parts.push("per_word_confidence=unavailable", "speech_duration=unavailable");
  } else {
    if (typeof meta.durationMs === "number" && Number.isFinite(meta.durationMs)) {
      parts.push(
        `speech_duration=${(meta.durationMs / 1000).toFixed(2)}s (${meta.durationMs}ms)`,
      );
    } else {
      parts.push("speech_duration=unavailable");
    }

    if (typeof meta.avgWordConfidence === "number") {
      parts.push(`avg_word_confidence=${meta.avgWordConfidence}`);
    }
    if (typeof meta.minWordConfidence === "number") {
      parts.push(`min_word_confidence=${meta.minWordConfidence}`);
    }
    if (typeof meta.endOfTurnConfidence === "number") {
      parts.push(`end_of_turn_confidence=${meta.endOfTurnConfidence}`);
    }
    if (meta.lowConfidenceWords && meta.lowConfidenceWords.length > 0) {
      parts.push(`low_confidence_words=[${meta.lowConfidenceWords.join(", ")}]`);
    }
  }

  const lines = [`Acoustic & timing evidence: ${parts.join(", ")}`];
  if (meta?.words && meta.words.length > 0 && meta.words.length <= 24) {
    const wordSummary = meta.words
      .map((w) => `${w.text}(${w.confidence.toFixed(2)})`)
      .join(" ");
    lines.push(`Word confidences: ${wordSummary}`);

    const reliableWords = meta.words
      .filter((w) => w.confidence >= RELIABLE_WORD_CONFIDENCE_THRESHOLD)
      .map((w) => w.text);
    const uncertainWords = meta.words
      .filter((w) => w.confidence < RELIABLE_WORD_CONFIDENCE_THRESHOLD)
      .map((w) => `${w.text}(${w.confidence.toFixed(2)})`);
    lines.push(
      `ASR word reliability (uncalibrated cue): reliable=[${
        reliableWords.length > 0 ? reliableWords.join(", ") : "none"
      }] | uncertain=[${
        uncertainWords.length > 0 ? uncertainWords.join(", ") : "none"
      }]`,
    );

    const notablePauses: string[] = [];
    for (let i = 1; i < meta.words.length; i += 1) {
      const gapMs = meta.words[i].startMs - meta.words[i - 1].endMs;
      if (gapMs >= NOTABLE_PAUSE_GAP_MS) {
        notablePauses.push(
          `${meta.words[i - 1].text}->${meta.words[i].text}:${gapMs}ms`,
        );
      }
    }
    if (notablePauses.length > 0) {
      lines.push(`Intra-utterance pauses (>=${NOTABLE_PAUSE_GAP_MS}ms): ${notablePauses.join(", ")}`);
    }
  }

  if (phoneticEvidence?.ipaSequence) {
    lines.push(
      `Supplementary phonetic evidence (IPA, uncertain): /${phoneticEvidence.ipaSequence}/ (tokens=${phoneticEvidence.tokenCount}, audio_duration=${(phoneticEvidence.sampleDurationMs / 1000).toFixed(2)}s, truncated=${phoneticEvidence.truncated}, model=${phoneticEvidence.source})`,
      `Phonetic caveat: ${phoneticEvidence.confidenceNote}`,
    );
  }

  return lines.join("\n");
}

function normalizeCandidateKind(
  rawKind: unknown,
  intentLabel: string | undefined,
  index: number,
): ReconstructionCandidateKind {
  if (typeof rawKind === "string") {
    const normalized = rawKind.trim().toLowerCase();
    if (normalized === "clarification") return "clarification";
    if (normalized === "alternative") return "alternative";
    if (normalized === "reconstruction") return "reconstruction";
  }
  if (intentLabel && /clarif/i.test(intentLabel)) {
    return "clarification";
  }
  return index === 0 ? "reconstruction" : "alternative";
}

function validateAndNormalizeReconstructions(
  rawCandidates: unknown,
  turnKey: string,
  shouldSuggest: boolean,
  latestFinalUtterance?: Pick<ConversationTurn, "text" | "acousticMetadata">,
): {
  suggestions: SuggestedResponse[];
  extractedClarificationPrompt: string | undefined;
  constraintViolationReason?: string;
} {
  if (!shouldSuggest || !Array.isArray(rawCandidates)) {
    return { suggestions: [], extractedClarificationPrompt: undefined };
  }

  const bounds = latestFinalUtterance
    ? deriveSoftWordCountBounds(latestFinalUtterance)
    : undefined;

  const parsed: Array<{
    text: string;
    candidateKind: ReconstructionCandidateKind;
    intentLabel: string;
    relevanceScore: number;
    effectiveScore: number;
    compatible: boolean;
    fit?: CandidateAcousticFit;
    originalIndex: number;
  }> = [];

  let extractedClarificationPrompt: string | undefined;

  for (let i = 0; i < rawCandidates.length; i += 1) {
    const item = rawCandidates[i];
    if (!item || typeof item !== "object") continue;
    const rec = item as RawGeminiCandidate;
    if (typeof rec.text !== "string") continue;

    const text = sanitizeSentenceText(rec.text);
    if (text.length < 2) continue;

    const rawLabel =
      typeof rec.intentLabel === "string" && rec.intentLabel.trim()
        ? rec.intentLabel.trim().slice(0, 36)
        : undefined;
    const candidateKind = normalizeCandidateKind(
      rec.candidateKind,
      rawLabel,
      parsed.length,
    );

    if (candidateKind === "clarification") {
      if (!extractedClarificationPrompt) {
        extractedClarificationPrompt = text;
      }
      continue;
    }

    const intentLabel =
      candidateKind === "reconstruction"
        ? "Suggested reconstruction"
        : "Alternative interpretation";

    const relevanceScore =
      typeof rec.relevanceScore === "number" &&
      Number.isFinite(rec.relevanceScore)
        ? Math.max(0, Math.min(1, rec.relevanceScore))
        : 0.7;

    const fit = latestFinalUtterance
      ? evaluateCandidateAcousticFit(text, latestFinalUtterance, bounds)
      : undefined;

    const compatible = fit
      ? !fit.severelyOverExpanded && fit.preservesNegation
      : true;
    // Equal weighting between Gemini's semantic relevance and deterministic ASR/acoustic
    // evidence fidelity prevents fluent paraphrases from overriding reliable ASR evidence.
    const effectiveScore = fit
      ? Number((relevanceScore * 0.5 + fit.acousticCompatibilityScore * 0.5).toFixed(3))
      : relevanceScore;

    parsed.push({
      text,
      candidateKind,
      intentLabel,
      relevanceScore,
      effectiveScore,
      compatible,
      fit,
      originalIndex: i,
    });
  }

  const compatibleCandidates = parsed.filter((c) => c.compatible);
  let constraintViolationReason: string | undefined;
  if (parsed.length > 0 && compatibleCandidates.length === 0) {
    constraintViolationReason =
      "Candidate reconstructions conflicted with utterance length or negation constraints.";
  } else if (parsed.length > compatibleCandidates.length) {
    constraintViolationReason =
      "Filtered an over-expanded or polarity-reversing reconstruction candidate.";
  }

  const candidatePool = compatibleCandidates;

  // Rank compatible candidates by combined relevance + acoustic/minimal-repair score,
  // breaking ties in favor of the model's primary reconstruction.
  candidatePool.sort((a, b) => {
    if (b.effectiveScore !== a.effectiveScore) {
      return b.effectiveScore - a.effectiveScore;
    }
    if (a.candidateKind !== b.candidateKind) {
      return a.candidateKind === "reconstruction" ? -1 : 1;
    }
    if (b.relevanceScore !== a.relevanceScore) {
      return b.relevanceScore - a.relevanceScore;
    }
    return a.originalIndex - b.originalIndex;
  });

  const seen = new Set<string>();
  const unique: SuggestedResponse[] = [];

  for (const candidate of candidatePool) {
    const key = normalizeDuplicateKey(candidate.text);
    if (!key || seen.has(key)) continue;
    seen.add(key);

    const assignedKind: ReconstructionCandidateKind =
      unique.length === 0 ? "reconstruction" : "alternative";
    const assignedLabel =
      assignedKind === "reconstruction"
        ? "Suggested reconstruction"
        : "Alternative interpretation";

    unique.push({
      id: `${turnKey}:cand:${unique.length + 1}`,
      rank: unique.length + 1,
      text: candidate.text,
      intentLabel: assignedLabel,
      candidateKind: assignedKind,
      relevanceScore: Number(candidate.effectiveScore.toFixed(2)),
    });

    if (unique.length === REQUIRED_CANDIDATE_COUNT) {
      break;
    }
  }

  return {
    suggestions: unique,
    extractedClarificationPrompt,
    ...(constraintViolationReason ? { constraintViolationReason } : {}),
  };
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
  mode: SuggestionMode = "reply",
  phoneticEvidence?: PhoneticEvidence,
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
    const isLatest = turn.turnKey === latestFinalUtterance.turnKey;
    if (mode === "reconstruct") {
      if (isLatest) {
        const latestLabel =
          turn.role === "user"
            ? "User ASR (to reconstruct, unconfirmed)"
            : "Partner";
        return `[${turn.timestamp}] ${latestLabel} (latest final): ${turn.text}`;
      }
      const isConfirmedUser =
        turn.role === "user" && turn.turnKey.startsWith("user:");
      const priorLabel =
        turn.role === "user"
          ? isConfirmedUser
            ? "User (confirmed)"
            : "User ASR (unconfirmed)"
          : "Partner";
      return `[${turn.timestamp}] ${priorLabel} (final): ${turn.text}`;
    }

    const speakerLabel = turn.role === "user" ? "User (confirmed)" : "Speaker";
    const tag = isLatest ? "latest final" : "final";
    return `[${turn.timestamp}] ${speakerLabel} (${tag}): ${turn.text}`;
  });

  const trimmedPartial = activePartialText?.trim();
  if (trimmedPartial) {
    lines.push(
      mode === "reconstruct"
        ? `[Live partial — user continuing]: ${trimmedPartial}`
        : `[Live partial — speaker continuing]: ${trimmedPartial}`,
    );
  }

  sections.push(["Transcript (oldest to newest):", ...lines].join("\n"));

  if (mode === "reconstruct") {
    sections.push(
      formatAcousticEvidenceForPrompt(latestFinalUtterance, phoneticEvidence),
    );
  }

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
    mode?: SuggestionMode;
    previousContextSummary?: ConversationContextSummary | null;
    forceSuggest?: boolean;
    latestFinalUtterance?: Pick<ConversationTurn, "text" | "acousticMetadata">;
  },
): SuggestionApiResponse {
  const mode: SuggestionMode = options?.mode ?? "reply";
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

  if (mode === "reconstruct") {
    const {
      suggestions,
      extractedClarificationPrompt,
      constraintViolationReason,
    } = validateAndNormalizeReconstructions(
      parsed.candidates,
      turnKey,
      opportunity.shouldSuggest,
      options?.latestFinalUtterance,
    );

    const rawClarificationPrompt =
      typeof parsed.clarificationPrompt === "string" &&
      parsed.clarificationPrompt.trim()
        ? sanitizeSentenceText(parsed.clarificationPrompt)
        : undefined;
    let clarificationPrompt =
      rawClarificationPrompt || extractedClarificationPrompt;

    const allCandidatesRejectedByConstraints =
      opportunity.shouldSuggest &&
      suggestions.length === 0 &&
      Boolean(constraintViolationReason);

    const meta = options?.latestFinalUtterance?.acousticMetadata;
    const hasLowAsrConfidence = Boolean(
      meta &&
        ((typeof meta.minWordConfidence === "number" &&
          meta.minWordConfidence < 0.6) ||
          (typeof meta.avgWordConfidence === "number" &&
            meta.avgWordConfidence < 0.7)),
    );

    const rawUncertainty =
      typeof parsed.uncertaintyLevel === "string"
        ? parsed.uncertaintyLevel.trim().toLowerCase()
        : "";
    let uncertaintyReason =
      typeof parsed.uncertaintyReason === "string" &&
      parsed.uncertaintyReason.trim()
        ? parsed.uncertaintyReason.trim().slice(0, 200)
        : undefined;

    // Guard against prior context causing the model to suppress an already complete,
    // intelligible utterance into an unselectable clarification prompt.
    let finalSuggestions = suggestions;
    let clarificationOverriddenForIntelligibleUtterance = false;
    if (
      opportunity.shouldSuggest &&
      finalSuggestions.length === 0 &&
      !allCandidatesRejectedByConstraints &&
      !hasLowAsrConfidence &&
      options?.latestFinalUtterance &&
      isCompleteIntelligibleUtteranceForFallback(
        options.latestFinalUtterance.text,
      )
    ) {
      const preservedText = sanitizeSentenceText(
        options.latestFinalUtterance.text,
      );
      if (preservedText.length >= 2) {
        finalSuggestions = [
          {
            id: `${turnKey}:cand:1`,
            rank: 1,
            text: preservedText,
            intentLabel: "Suggested reconstruction",
            candidateKind: "reconstruction",
            relevanceScore: 0.72,
          },
        ];
        clarificationOverriddenForIntelligibleUtterance = true;
        if (!uncertaintyReason && (clarificationPrompt || parsed.requiresClarification === true)) {
          uncertaintyReason =
            "Kept the recognized utterance as a selectable candidate despite an uncertain context shift.";
        }
        clarificationPrompt = undefined;
      }
    }

    if (allCandidatesRejectedByConstraints && !clarificationPrompt) {
      clarificationPrompt =
        "Could you repeat or clarify what you meant? The recognized words and candidate lengths did not match reliably.";
    }

    const requiresClarification = clarificationOverriddenForIntelligibleUtterance
      ? false
      : parsed.requiresClarification === true ||
        allCandidatesRejectedByConstraints ||
        Boolean(extractedClarificationPrompt && finalSuggestions.length === 0) ||
        Boolean(clarificationPrompt && parsed.requiresClarification !== false);

    const uncertaintyLevel: ReconstructionUncertaintyLevel =
      rawUncertainty === "uncertain" ||
      clarificationOverriddenForIntelligibleUtterance ||
      requiresClarification ||
      hasLowAsrConfidence ||
      finalSuggestions.length > 1
        ? "uncertain"
        : "clear";

    if (!uncertaintyReason && allCandidatesRejectedByConstraints) {
      uncertaintyReason = constraintViolationReason;
    } else if (!uncertaintyReason && hasLowAsrConfidence) {
      uncertaintyReason =
        "ASR reported low word-level confidence; review candidate interpretations carefully.";
    }

    if (
      opportunity.shouldSuggest &&
      finalSuggestions.length === 0 &&
      (!requiresClarification || !clarificationPrompt)
    ) {
      throw new SuggestionServiceError(
        "GEMINI_INCOMPLETE_CANDIDATES",
        502,
        "Reconstruction service returned neither a candidate message nor a clarification request.",
      );
    }

    return {
      mode: "reconstruct",
      opportunity,
      context,
      suggestions: opportunity.shouldSuggest ? finalSuggestions : [],
      uncertaintyLevel,
      ...(uncertaintyReason ? { uncertaintyReason } : {}),
      requiresClarification: opportunity.shouldSuggest
        ? requiresClarification
        : false,
      ...(opportunity.shouldSuggest && clarificationPrompt
        ? { clarificationPrompt }
        : {}),
    };
  }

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
    mode: "reply",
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

const RECONSTRUCTION_RESPONSE_SCHEMA = {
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
    uncertaintyLevel: {
      type: Type.STRING,
    },
    uncertaintyReason: {
      type: Type.STRING,
    },
    requiresClarification: {
      type: Type.BOOLEAN,
    },
    clarificationPrompt: {
      type: Type.STRING,
    },
    candidates: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          text: { type: Type.STRING },
          candidateKind: { type: Type.STRING },
          intentLabel: { type: Type.STRING },
          relevanceScore: { type: Type.NUMBER },
        },
        required: ["text", "candidateKind", "intentLabel", "relevanceScore"],
      },
    },
  },
  required: [
    "opportunity",
    "context",
    "uncertaintyLevel",
    "requiresClarification",
    "candidates",
  ],
} as const;

export function buildGeminiRequestConfig(
  payload: SuggestionRequestPayload,
  model: string = GEMINI_MODEL,
  abortSignal?: AbortSignal,
) {
  const mode: SuggestionMode = payload.mode ?? "reply";
  const phoneticEvidence =
    mode === "reconstruct" && payload.phoneticEvidence?.ipaSequence
      ? payload.phoneticEvidence
      : undefined;
  const transcriptBlock = formatConversationForPrompt(
    payload.history,
    payload.latestFinalUtterance,
    payload.activePartialText,
    payload.previousContextSummary,
    mode,
    phoneticEvidence,
  );

  if (mode === "reconstruct") {
    const hasPhoneticEvidence = Boolean(phoneticEvidence);
    const systemInstruction = [
      "You are NeuroTalk, an assistive English message-reconstruction engine helping a speaker with dysarthria communicate intelligibly.",
      "Your task is to infer the most likely intended message that the microphone speaker tried to say — NOT to reply to them as a conversation partner.",
      hasPhoneticEvidence
        ? "Evidence grounding: You receive the verbatim ASR transcript, preceding conversation context (distinguishing 'User (confirmed)' from 'User ASR (unconfirmed)'), any live partial transcript, genuine ASR timing/confidence metadata (speech duration, word-level confidence, and soft plausible word-count range when available), and supplementary IPA phonetic evidence extracted from the speaker's audio."
        : "Evidence grounding: You receive the verbatim ASR transcript, preceding conversation context (distinguishing 'User (confirmed)' from 'User ASR (unconfirmed)'), any live partial transcript, and genuine ASR timing/confidence metadata (speech duration, word-level confidence, and soft plausible word-count range when available). You do NOT receive raw audio waveforms or phonetic alignments.",
      "",
      "STEP 1 — Context & Factual Grounding:",
      "- Separate explicitly stated facts from unconfirmed ASR and uncertain cross-turn inferences.",
      "- Update context: currentTopic (2-6 words), summaryLine (1 brief factual sentence), and up to 3 transcript-grounded discussionPoints.",
      "- Preserve explicit statements as facts. Represent any inferred cross-turn relationship (such as an unstated destination, person, object, pronoun target, or intention across turns—e.g. 'I want to go home.' followed by 'I don't want to go.') as uncertain or omit the unstated link rather than asserting it as confirmed fact.",
      "- NEVER treat 'User ASR (unconfirmed)' turns or uncertain context inferences as confirmed facts or hard constraints on subsequent utterances.",
      payload.forceSuggest
        ? "- User explicitly requested reconstruction now: set opportunity.shouldSuggest = true with a 1-sentence reason."
        : [
            "- Evaluate short meaningful utterances too (e.g., 'Want water', 'Water please', 'Need help', 'Pain left', or short replies like 'I see') -> set opportunity.shouldSuggest = true.",
            "- Incomplete or cut-off speech fragments with missing words (e.g., 'I need the', 'Please bring me') still represent attempted communication -> set opportunity.shouldSuggest = true, requiresClarification = true, clarificationPrompt = brief question asking what was meant, and candidates = [].",
            "- Set opportunity.shouldSuggest = false ONLY for pure hesitation/noise with no communicative intent (e.g., 'um', 'uh', 'hmm').",
          ].join("\n"),
      "",
      "STEP 2 — Minimal, Acoustic-Constrained Reconstruction & Context Non-Override:",
      "- Distinguish: (1) words with relatively reliable ASR evidence, (2) words with uncertain ASR evidence, (3) corrections supported by the available transcript, timing, and context evidence, and (4) alternatives that are merely linguistically plausible.",
      "- Treat ASR word confidence as an uncalibrated relative cue, NOT a calibrated probability of correctness: high-confidence words should generally be preserved unless compelling evidence indicates an error, while low-confidence words can be reconsidered against surrounding words, timing/pauses, and conversation context even when the raw ASR sentence reads fluently.",
      ...(hasPhoneticEvidence
        ? [
            "- Treat the supplementary IPA phonetic sequence as uncertain acoustic evidence, NOT ground truth (the phoneme recognizer is uncalibrated for dysarthric speech and may omit, merge, or emit non-English phones). Do NOT enforce rigid phoneme-count-to-word-count matching. Use the IPA cues together with word confidence and context only to distinguish acoustically plausible interpretations when ASR is uncertain or degraded.",
          ]
        : []),
      "- Prefer minimal repairs and localized corrections around uncertain words over rewriting or paraphrasing an entire utterance. Keep the speaker's original wording unchanged when the utterance is already understandable and ASR evidence is reliable.",
      "- Do NOT automatically add unrequested politeness fillers ('please', 'I would like', 'some', 'thank you') or stylistic expansions not supported by ASR or context. Do NOT penalize brief or telegraphic speech (e.g., 'Want water.', 'Pain left.') merely for grammatical incompleteness (prefer e.g. 'I want water.' or 'Want water.' over 'I would like some water, please.').",
      "- Use conversational context ONLY to resolve genuinely ambiguous or low-confidence words—never to manufacture missing content or override strong ASR evidence. NEVER let prior context override an already complete, intelligible current utterance (e.g., if the speaker changes topics or asks a clear question such as 'Would you like tea or coffee?' after an earlier incomplete turn), and NEVER reject a complete, intelligible utterance simply because it differs from prior context.",
      "- Respect the provided soft_word_range (derived from speech duration and ASR word count): allow natural telegraphic repair when helpful (e.g. 'Pain left.' -> 'I have pain on my left side.'), but NEVER produce runaway multi-sentence expansions or unrelated sentences.",
      "- NEVER add unsupported names, symptoms, medications, dosages, dates, numbers, locations, or intentions.",
      "- NEVER reverse negation or polarity (e.g., preserve 'don't', 'not', 'no', 'never', and do not insert negation when reliable ASR is positive). Preserve critical names, numbers, and locations.",
      "- Do NOT assume grammatical fluency means ASR correctness, and do NOT present a speculative contextual guess as certain.",
      "",
      "STEP 3 — Candidate Ranking, Uncertainty & Clarification:",
      "- Rank up to 3 genuinely distinct candidates by combining localized fidelity to reliable ASR words, reconsideration of uncertain words supported by transcript/timing/context, and acoustic compatibility (assign relevanceScore 0.0-1.0). Rank evidence-supported localized corrections ahead of alternatives that are merely fluent paraphrases.",
      "- Distinguish candidate types clearly:",
      "  * Primary minimal repair (candidateKind: 'reconstruction', intentLabel: 'Suggested reconstruction'): Closest plausible intended message preserving reliable ASR words and phrasing when already understandable.",
      "  * Context-supported alternative (candidateKind: 'alternative', intentLabel: 'Alternative interpretation'): Include up to 2 distinct alternatives ONLY when genuine ambiguity exists (for example, low word-confidence or a plausible localized ASR substitution).",
      "- Return 1 candidate when intent is clear and reliable ASR evidence requires no alternative (uncertaintyLevel: 'clear', requiresClarification: false). NEVER generate paraphrase alternatives merely to pad to 3 candidates.",
      "- If the current ASR utterance is complete and intelligible with no credible evidence of ASR corruption, preserve it unchanged as a selectable candidate rather than returning candidates = [] with requiresClarification = true (you may set uncertaintyLevel: 'uncertain' with a brief uncertaintyReason if context feels mismatched).",
      "- Set requiresClarification: true, uncertaintyLevel: 'uncertain', and candidates = [] ONLY when the current utterance itself is too incomplete, degraded, or ambiguous to reconstruct reliably (e.g. cut-off fragments like 'I need the' or very low-confidence garbled words).",
      "- NEVER place a clarification question inside candidates as though it were the user's intended spoken message.",
    ].join("\n");

    const prompt = `${transcriptBlock}\n\nReconstruct the intended message for the latest finalized User ASR turn.`;

    return {
      model,
      contents: prompt,
      config: {
        systemInstruction,
        responseMimeType: "application/json",
        responseSchema: RECONSTRUCTION_RESPONSE_SCHEMA,
        ...(model === FALLBACK_GEMINI_MODEL
          ? { thinkingConfig: { thinkingLevel: ThinkingLevel.LOW } }
          : {}),
        ...(abortSignal ? { abortSignal } : {}),
      },
    };
  }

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
      mode: payload.mode ?? "reply",
      previousContextSummary: payload.previousContextSummary,
      forceSuggest: payload.forceSuggest,
      latestFinalUtterance: payload.latestFinalUtterance,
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
        budgetAfterBackoff >= minRetryRemainingMs &&
        (mapped.code === "GEMINI_TIMEOUT" ||
          (!consumedFullAttemptTimeout &&
            (mapped.code === "GEMINI_EMPTY_RESPONSE" ||
              mapped.code === "GEMINI_MALFORMED_RESPONSE" ||
              mapped.code === "GEMINI_INCOMPLETE_CANDIDATES" ||
              mapped.code === "GEMINI_SERVICE_UNAVAILABLE" ||
              mapped.code === "GEMINI_NETWORK_ERROR")));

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

