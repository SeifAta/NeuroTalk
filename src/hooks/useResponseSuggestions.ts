import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { FinalizedUtterance, ListeningStatus } from "../types/transcription";
import type {
  ContinuationAssemblyGroup,
  ConversationContextSummary,
  ConversationRole,
  ConversationTurn,
  EarlyOpportunitySignal,
  OpportunityAssessment,
  PhoneticEvidence,
  ReconstructedTurnReplacements,
  ReconstructionUncertaintyLevel,
  SpeakerRoleOverrides,
  SuggestedResponse,
  SuggestionApiResponse,
  SuggestionError,
  SuggestionMode,
  SuggestionRequestPayload,
  SuggestionStatus,
  SuggestionTargetTurn,
  UtteranceCaptureModes,
} from "../types/suggestions";
import {
  assembleContinuationTexts,
  assessReconstructionOpportunity,
  assessResponseOpportunity,
  buildAllFinalTurns,
  buildEvaluationTurns,
  buildHistoryForSuggestionRequest,
  buildLiveConversationContext,
  buildTargetTurnFromGroup,
  classifyPartialSignal,
  computeContinuationWaitMs,
  deriveOpenPromptState,
  isUtteranceIncompleteForEvaluation,
  mergeAcousticMetadata,
  reassessAfterRoleChange,
  reconcileContextSummaryForRoleChange,
  stepContinuationBuffer,
  syncContextSummaryWithTurn,
  targetTurnReferencesUtterance,
  type ContinuationBuffer,
  type RecentEvaluatedUnit,
} from "../utils/transcriptProcessing";

import type { ContinuationAudioResult } from "./useSpeechTranscription";

export const EARLY_ASSESSMENT_DEBOUNCE_MS = 450;

export function shouldFlushBufferOnListeningTransition(
  prevStatus: ListeningStatus | undefined,
  nextStatus: ListeningStatus | undefined,
): boolean {
  return (
    prevStatus === "listening" &&
    nextStatus !== undefined &&
    nextStatus !== "listening"
  );
}

export function retrieveTurnAudioForMode({
  mode,
  targetTurn,
  getContinuationGroupAudio,
}: {
  mode: SuggestionMode;
  targetTurn: SuggestionTargetTurn | null | undefined;
  getContinuationGroupAudio?: (
    utteranceIds: readonly string[],
  ) => ContinuationAudioResult;
}): ContinuationAudioResult {
  const utteranceIds =
    targetTurn?.contributingTurnKeys && targetTurn.contributingTurnKeys.length > 0
      ? targetTurn.contributingTurnKeys
      : targetTurn?.turnKey
        ? [targetTurn.turnKey]
        : [];

  if (mode !== "reconstruct") {
    return {
      available: false,
      reason: "reply_mode_isolated",
      includedUtteranceIds: [],
      missingUtteranceIds: [...utteranceIds],
    };
  }

  if (utteranceIds.length === 0) {
    return {
      available: false,
      reason: "empty_keys",
      includedUtteranceIds: [],
      missingUtteranceIds: [],
    };
  }

  if (!getContinuationGroupAudio) {
    return {
      available: false,
      reason: "audio_unavailable",
      includedUtteranceIds: [],
      missingUtteranceIds: [...utteranceIds],
    };
  }

  return getContinuationGroupAudio(utteranceIds);
}

export const CLIENT_SUGGESTION_TOTAL_BUDGET_MS = 12000;
export const MAX_PHONEME_CLIENT_WAIT_MS = 6500;
export const MIN_GEMINI_RESERVE_MS = 5500;
const MAX_PHONEME_CACHE_ENTRIES = 24;

export function computePhonemeWaitBudgetMs(
  overallDeadlineMs: number,
  nowMs: number = Date.now(),
): number {
  const remainingOverall = Math.max(0, overallDeadlineMs - nowMs);
  const availableForPhonemes = Math.max(
    0,
    remainingOverall - MIN_GEMINI_RESERVE_MS,
  );
  return Math.min(MAX_PHONEME_CLIENT_WAIT_MS, availableForPhonemes);
}

export function buildPhonemeCacheKey(
  turnKey: string,
  includedUtteranceIds: readonly string[],
  pcmByteLength: number,
  truncated: boolean,
): string {
  return `${turnKey}::${includedUtteranceIds.join(",")}::${pcmByteLength}::${truncated ? 1 : 0}`;
}

export async function resolvePhoneticEvidenceForTurn({
  mode,
  targetTurn,
  getContinuationGroupAudio,
  cache,
  parentSignal,
  overallDeadlineMs = Date.now() + CLIENT_SUGGESTION_TOTAL_BUDGET_MS,
  fetchFn = fetch,
}: {
  mode: SuggestionMode;
  targetTurn: SuggestionTargetTurn | null | undefined;
  getContinuationGroupAudio?: (
    utteranceIds: readonly string[],
  ) => ContinuationAudioResult;
  cache?: Map<string, PhoneticEvidence | null>;
  parentSignal?: AbortSignal;
  overallDeadlineMs?: number;
  fetchFn?: typeof fetch;
}): Promise<PhoneticEvidence | undefined> {
  if (mode !== "reconstruct" || parentSignal?.aborted || !targetTurn) {
    return undefined;
  }

  const audioResult = retrieveTurnAudioForMode({
    mode,
    targetTurn,
    getContinuationGroupAudio,
  });

  if (
    !audioResult.available ||
    audioResult.pcm.length === 0 ||
    audioResult.sampleRate !== 16000 ||
    audioResult.durationMs <= 0
  ) {
    return undefined;
  }

  const cacheKey = buildPhonemeCacheKey(
    targetTurn.turnKey,
    audioResult.includedUtteranceIds,
    audioResult.pcm.byteLength,
    audioResult.truncated,
  );
  if (cache?.has(cacheKey)) {
    return cache.get(cacheKey) ?? undefined;
  }

  const budgetMs = computePhonemeWaitBudgetMs(overallDeadlineMs);
  if (budgetMs < 200) {
    return undefined;
  }

  const localController = new AbortController();
  let timedOut = false;
  let timeoutId: ReturnType<typeof setTimeout> | undefined;

  const onParentAbort = () => {
    localController.abort(parentSignal?.reason);
  };
  parentSignal?.addEventListener("abort", onParentAbort, { once: true });

  timeoutId = setTimeout(() => {
    timedOut = true;
    localController.abort(new Error("Phonetic timeout budget reached"));
  }, budgetMs);

  try {
    const pcmArrayBuffer: ArrayBuffer =
      audioResult.pcm.buffer instanceof ArrayBuffer &&
      audioResult.pcm.byteOffset === 0 &&
      audioResult.pcm.byteLength === audioResult.pcm.buffer.byteLength
        ? audioResult.pcm.buffer
        : audioResult.pcm.slice().buffer;

    const response = await fetchFn("/api/phonemes", {
      method: "POST",
      headers: {
        "Content-Type": "application/octet-stream",
        "X-Turn-Key": targetTurn.turnKey,
        "X-Utterance-Ids": audioResult.includedUtteranceIds.join(","),
        "X-Audio-Sample-Rate": String(audioResult.sampleRate),
        "X-Audio-Truncated": String(Boolean(audioResult.truncated)),
        "X-Phoneme-Timeout-Ms": String(Math.round(budgetMs)),
      },
      cache: "no-store",
      redirect: "manual",
      signal: localController.signal,
      body: pcmArrayBuffer,
    });

    if (parentSignal?.aborted || timedOut || !response.ok) {
      return undefined;
    }

    const contentType = response.headers.get("content-type")?.toLowerCase() ?? "";
    if (contentType && !contentType.includes("application/json")) {
      return undefined;
    }

    const parsed = (await response.json()) as {
      available?: boolean;
      reason?: string;
      phoneticEvidence?: PhoneticEvidence | null;
    };

    if (parentSignal?.aborted || timedOut) {
      return undefined;
    }

    if (
      parsed?.available === true &&
      parsed.phoneticEvidence &&
      typeof parsed.phoneticEvidence.ipaSequence === "string" &&
      parsed.phoneticEvidence.ipaSequence.trim().length > 0
    ) {
      if (cache) {
        if (cache.size >= MAX_PHONEME_CACHE_ENTRIES) {
          const oldestKey = cache.keys().next().value;
          if (oldestKey !== undefined) {
            cache.delete(oldestKey);
          }
        }
        cache.set(cacheKey, parsed.phoneticEvidence);
      }
      return parsed.phoneticEvidence;
    }

    if (parsed?.available === false && parsed.reason === "empty_output" && cache) {
      if (cache.size >= MAX_PHONEME_CACHE_ENTRIES) {
        const oldestKey = cache.keys().next().value;
        if (oldestKey !== undefined) {
          cache.delete(oldestKey);
        }
      }
      cache.set(cacheKey, null);
    }

    return undefined;
  } catch {
    return undefined;
  } finally {
    if (timeoutId !== undefined) {
      clearTimeout(timeoutId);
    }
    parentSignal?.removeEventListener("abort", onParentAbort);
  }
}

export function buildSuggestionRequestPayload({
  mode,
  history,
  latestFinalUtterance,
  activePartialText,
  previousContextSummary,
  forceSuggest,
}: {
  mode: SuggestionMode;
  history: ConversationTurn[];
  latestFinalUtterance: ConversationTurn;
  activePartialText?: string;
  previousContextSummary: ConversationContextSummary | null;
  forceSuggest: boolean;
}): SuggestionRequestPayload {
  const trimmedPartial = activePartialText?.trim();
  return {
    mode,
    history,
    latestFinalUtterance,
    ...(trimmedPartial ? { activePartialText: trimmedPartial } : {}),
    previousContextSummary,
    forceSuggest,
  };
}

export async function fetchSuggestionsFromServer({
  mode,
  history,
  latestFinalUtterance,
  activePartialText,
  previousContextSummary,
  forceSuggest,
  signal,
  fetchFn = fetch,
}: {
  mode: SuggestionMode;
  history: ConversationTurn[];
  latestFinalUtterance: ConversationTurn;
  activePartialText?: string;
  previousContextSummary: ConversationContextSummary | null;
  forceSuggest: boolean;
  signal?: AbortSignal;
  fetchFn?: typeof fetch;
}): Promise<{
  response: Response;
  contentType: string | null;
  rawText: string;
}> {
  const payload = buildSuggestionRequestPayload({
    mode,
    history,
    latestFinalUtterance,
    activePartialText,
    previousContextSummary,
    forceSuggest,
  });

  const timeoutController = new AbortController();
  let timedOut = false;
  const timeoutId = setTimeout(() => {
    timedOut = true;
    timeoutController.abort();
  }, 25000);
  const onParentAbort = () => timeoutController.abort();
  if (signal?.aborted) {
    clearTimeout(timeoutId);
    timeoutController.abort();
  } else {
    signal?.addEventListener("abort", onParentAbort, { once: true });
  }

  try {
    const response = await fetchFn("/api/suggestions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      cache: "no-store",
      redirect: "manual",
      signal: timeoutController.signal,
      body: JSON.stringify(payload),
    });

    const contentType = response.headers.get("content-type");
    const rawText =
      response.type === "opaqueredirect" ? "" : await response.text();

    return { response, contentType, rawText };
  } catch (err) {
    if (timedOut && !signal?.aborted) {
      throw new Error("The suggestion request timed out waiting for the server.");
    }
    throw err;
  } finally {
    clearTimeout(timeoutId);
    signal?.removeEventListener("abort", onParentAbort);
  }
}

interface UseResponseSuggestionsParams {
  utterances: FinalizedUtterance[];
  partialTranscript: string;
  listeningStatus?: ListeningStatus;
  getContinuationGroupAudio?: (
    utteranceIds: readonly string[],
  ) => ContinuationAudioResult;
}

export interface StagedDraft {
  candidateId: string | null;
  text: string;
  targetTurn: SuggestionTargetTurn | null;
}

export type ParsedSuggestionHttpResult =
  | {
      kind: "ready";
      mode?: SuggestionMode;
      context: ConversationContextSummary | null;
      reason: string | null;
      suggestions: SuggestedResponse[];
      uncertaintyLevel?: ReconstructionUncertaintyLevel;
      uncertaintyReason?: string;
      requiresClarification?: boolean;
      clarificationPrompt?: string;
    }
  | {
      kind: "no_opportunity";
      mode?: SuggestionMode;
      context: ConversationContextSummary | null;
      reason: string | null;
      suggestions: [];
    }
  | {
      kind: "error";
      error: SuggestionError;
    };

export interface SuggestionResponseMeta {
  redirected?: boolean;
  responseType?: string;
}

const PROXY_AUTH_ERROR: SuggestionError = {
  code: "PROXY_AUTH_REDIRECT",
  message:
    "Preview session verification interrupted the suggestion request. Reload the preview tab and try again.",
};

const SERVER_UNAVAILABLE_HTML_ERROR: SuggestionError = {
  code: "SERVER_UNAVAILABLE_HTML",
  message:
    "The suggestion server is temporarily restarting or unavailable. Please try again in a moment.",
};

/**
 * Pure HTTP response parser for POST /api/suggestions.
 * - Never silently converts a 4xx/5xx, redirect, or unreadable response into no_opportunity.
 * - Distinguishes AI Studio warmup.html (SERVER_UNAVAILABLE_HTML) from preview-proxy
 *   auth redirects / cookie checks (PROXY_AUTH_REDIRECT).
 * - Preserves genuine JSON error codes and messages.
 * - Treats valid `shouldSuggest: false` responses as a successful no_opportunity
 *   with 0 suggestions, even if extra candidate entries were present.
 */
export function parseSuggestionHttpResponse(
  status: number,
  ok: boolean,
  contentType: string | null,
  rawText: string,
  meta?: SuggestionResponseMeta,
): ParsedSuggestionHttpResult {
  const responseType = meta?.responseType ?? "basic";
  const redirected = Boolean(meta?.redirected);

  if (
    responseType === "opaqueredirect" ||
    redirected ||
    (status >= 300 && status < 400)
  ) {
    return {
      kind: "error",
      error: PROXY_AUTH_ERROR,
    };
  }

  const trimmed = rawText.trim();
  const normalizedContentType = contentType?.toLowerCase() ?? "";
  const isHtmlContentType = normalizedContentType.includes("text/html");
  const isWarmupHtml =
    /<title>\s*Starting Server\.\.\.\s*<\/title>/i.test(trimmed) ||
    trimmed.includes("Starting Server...");
  const isAuthHtml =
    trimmed.includes("__cookie_check") ||
    trimmed.includes("_aistudio-iframe.js") ||
    /<title>\s*Cookie check\s*<\/title>/i.test(trimmed) ||
    trimmed.includes("__SECURE-aistudio");
  const looksLikeHtmlBody =
    trimmed.startsWith("<") || isWarmupHtml || isAuthHtml;
  const looksLikeNonJsonContentType = Boolean(
    normalizedContentType && !normalizedContentType.includes("application/json"),
  );

  if (!trimmed) {
    if (!ok) {
      return {
        kind: "error",
        error: {
          code: `HTTP_${status}`,
          message:
            status === 504
              ? "The suggestion request timed out. Please try again."
              : `The suggestion server returned an empty error response (HTTP ${status}).`,
        },
      };
    }
    return {
      kind: "error",
      error: {
        code: "EMPTY_RESPONSE",
        message:
          "The suggestion server returned an empty response. Please try again.",
      },
    };
  }

  let parsed: Partial<
    SuggestionApiResponse & { error?: string; code?: string }
  >;
  try {
    parsed = JSON.parse(trimmed) as Partial<
      SuggestionApiResponse & { error?: string; code?: string }
    >;
  } catch {
    if (isHtmlContentType || looksLikeHtmlBody) {
      if (isWarmupHtml) {
        return {
          kind: "error",
          error: SERVER_UNAVAILABLE_HTML_ERROR,
        };
      }

      if (isAuthHtml) {
        return {
          kind: "error",
          error: PROXY_AUTH_ERROR,
        };
      }

      if (!ok && (status === 502 || status === 503 || status === 504)) {
        return {
          kind: "error",
          error: {
            code: `HTTP_${status}`,
            message:
              status === 504
                ? "The suggestion request timed out before the server responded. Please try again."
                : "The suggestion service is temporarily unavailable. Please try again shortly.",
          },
        };
      }

      return {
        kind: "error",
        error: {
          code: "NON_JSON_RESPONSE",
          message: "Received an unreadable response from the suggestion server.",
        },
      };
    }

    if (!ok) {
      return {
        kind: "error",
        error: {
          code: `HTTP_${status}`,
          message: `The suggestion server returned an unexpected error (HTTP ${status}).`,
        },
      };
    }

    return {
      kind: "error",
      error: {
        code: looksLikeNonJsonContentType ? "NON_JSON_RESPONSE" : "MALFORMED_JSON",
        message: "Received an unreadable response from the suggestion server.",
      },
    };
  }

  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    return {
      kind: "error",
      error: {
        code: "MALFORMED_JSON",
        message: "Received an unreadable response from the suggestion server.",
      },
    };
  }

  if (!ok) {
    return {
      kind: "error",
      error: {
        code: parsed.code || `HTTP_${status}`,
        message:
          parsed.error ||
          `Failed to evaluate response suggestions (HTTP ${status}).`,
      },
    };
  }

  if (
    !parsed.opportunity ||
    typeof parsed.opportunity !== "object" ||
    typeof parsed.opportunity.shouldSuggest !== "boolean"
  ) {
    return {
      kind: "error",
      error: {
        code: "MALFORMED_RESPONSE",
        message:
          "The suggestion server returned an incomplete evaluation payload.",
      },
    };
  }

  const shouldSuggest = parsed.opportunity.shouldSuggest === true;
  const reason =
    typeof parsed.opportunity.reason === "string" &&
    parsed.opportunity.reason.trim()
      ? parsed.opportunity.reason.trim()
      : null;
  const context =
    parsed.context && typeof parsed.context === "object"
      ? parsed.context
      : null;

  const responseMode: SuggestionMode =
    parsed.mode === "reconstruct" ? "reconstruct" : "reply";

  if (!shouldSuggest) {
    return {
      kind: "no_opportunity",
      mode: responseMode,
      context,
      reason,
      suggestions: [],
    };
  }

  const rawSuggestions = Array.isArray(parsed.suggestions)
    ? parsed.suggestions
    : [];

  if (responseMode === "reconstruct") {
    let extractedClarification: string | undefined;
    const selectableSuggestions: SuggestedResponse[] = [];
    for (const candidate of rawSuggestions) {
      if (!candidate || typeof candidate !== "object") continue;
      if (candidate.candidateKind === "clarification") {
        if (!extractedClarification && typeof candidate.text === "string" && candidate.text.trim()) {
          extractedClarification = candidate.text.trim();
        }
        continue;
      }
      selectableSuggestions.push(candidate);
    }

    const clarificationPrompt =
      typeof parsed.clarificationPrompt === "string" &&
      parsed.clarificationPrompt.trim()
        ? parsed.clarificationPrompt.trim()
        : extractedClarification;

    const requiresClarification =
      parsed.requiresClarification === true ||
      Boolean(extractedClarification && selectableSuggestions.length === 0) ||
      Boolean(clarificationPrompt && parsed.requiresClarification !== false);

    const uncertaintyLevel: ReconstructionUncertaintyLevel =
      parsed.uncertaintyLevel === "uncertain" ||
      requiresClarification ||
      selectableSuggestions.length > 1
        ? "uncertain"
        : "clear";

    const uncertaintyReason =
      typeof parsed.uncertaintyReason === "string" &&
      parsed.uncertaintyReason.trim()
        ? parsed.uncertaintyReason.trim()
        : undefined;

    if (
      selectableSuggestions.length >= 1 &&
      selectableSuggestions.length <= 3
    ) {
      return {
        kind: "ready",
        mode: "reconstruct",
        context,
        reason,
        suggestions: selectableSuggestions,
        uncertaintyLevel,
        ...(uncertaintyReason ? { uncertaintyReason } : {}),
        requiresClarification,
        ...(clarificationPrompt ? { clarificationPrompt } : {}),
      };
    }

    if (requiresClarification && clarificationPrompt && selectableSuggestions.length === 0) {
      return {
        kind: "ready",
        mode: "reconstruct",
        context,
        reason,
        suggestions: [],
        uncertaintyLevel: "uncertain",
        ...(uncertaintyReason ? { uncertaintyReason } : {}),
        requiresClarification: true,
        clarificationPrompt,
      };
    }

    return {
      kind: "error",
      error: {
        code: "INCOMPLETE_SUGGESTIONS",
        message:
          "The reconstruction service returned neither candidate messages nor a clarification prompt.",
      },
    };
  }

  if (rawSuggestions.length === 3) {
    return {
      kind: "ready",
      mode: "reply",
      context,
      reason,
      suggestions: rawSuggestions,
    };
  }

  return {
    kind: "error",
    error: {
      code: "INCOMPLETE_SUGGESTIONS",
      message:
        "The suggestion service returned an unexpected number of candidates.",
    },
  };
}

/**
 * Synchronous draft-and-confirmation guard so rapid double-clicks or repeated
 * calls within a single render frame cannot confirm the same draft twice, and
 * every staged/edited draft retains its explicit originating target turn.
 */
export function createDraftGuard() {
  let staged: StagedDraft | null = null;
  let userTurnSeq = 0;

  return {
    getCurrent(): StagedDraft | null {
      return staged;
    },
    stage(
      candidateId: string | null,
      text: string,
      targetTurn: SuggestionTargetTurn | null = null,
    ): StagedDraft | null {
      const cleaned = text.trim();
      if (!cleaned) return staged;
      const preservedTarget =
        targetTurn ??
        (staged && staged.candidateId === candidateId ? staged.targetTurn : null);
      staged = {
        candidateId,
        text: cleaned,
        targetTurn: preservedTarget,
      };
      return staged;
    },
    clear(): void {
      staged = null;
    },
    clearIfRejected(candidateId: string): boolean {
      if (staged && staged.candidateId === candidateId) {
        staged = null;
        return true;
      }
      return false;
    },
    consumeForConfirmation(
      fallbackAnchorKey: string,
      timestamp: string,
    ): ConversationTurn | null {
      if (!staged) return null;
      const text = staged.text.trim();
      const anchorKey = staged.targetTurn?.turnKey || fallbackAnchorKey;
      staged = null;
      if (!text) return null;
      userTurnSeq += 1;
      return {
        turnKey: `user:${userTurnSeq}:${Date.now()}::after::${anchorKey}`,
        role: "user",
        text,
        timestamp,
        isFinal: true,
      };
    },
    reset(): void {
      staged = null;
      userTurnSeq = 0;
    },
  };
}

export interface SuggestionViewSnapshot {
  status: SuggestionStatus;
  targetTurn: SuggestionTargetTurn | null;
  suggestionsTurn: SuggestionTargetTurn | null;
  suggestions: SuggestedResponse[];
  opportunityReason: string | null;
  error: SuggestionError | null;
  selectedResponse: string | null;
  selectedDraftTargetTurn: SuggestionTargetTurn | null;
  uncertaintyLevel?: ReconstructionUncertaintyLevel | null;
  uncertaintyReason?: string | null;
  requiresClarification?: boolean;
  clarificationPrompt?: string | null;
}

export function createSuggestionTargetTurn(
  turn: Pick<ConversationTurn, "turnKey" | "text" | "timestamp">,
  utterances: FinalizedUtterance[],
): SuggestionTargetTurn {
  const index = utterances.findIndex((u) => u.id === turn.turnKey);
  return {
    turnKey: turn.turnKey,
    ...(index !== -1 ? { turnNumber: index + 1 } : {}),
    text: turn.text.trim(),
    timestamp: turn.timestamp,
  };
}

/**
 * Pure transition for starting a new suggestion evaluation: immediately clears
 * stale suggestion cards and opportunity metadata while preserving any actively
 * selected or edited draft and its originating targetTurn.
 */
export function beginSuggestionEvaluationState(
  prev: SuggestionViewSnapshot,
  nextTargetTurn: SuggestionTargetTurn,
): SuggestionViewSnapshot {
  return {
    ...prev,
    status: "evaluating",
    targetTurn: nextTargetTurn,
    suggestionsTurn: null,
    suggestions: [],
    opportunityReason: null,
    error: null,
    uncertaintyLevel: null,
    uncertaintyReason: null,
    requiresClarification: false,
    clarificationPrompt: null,
  };
}

/**
 * Pure guard ensuring delayed/superseded HTTP responses can never overwrite
 * newer target turns or suggestion state.
 */
export function isSuggestionResponseCurrent(params: {
  aborted: boolean;
  activeSeq: number;
  responseSeq: number;
  activeTargetTurnKey: string | null;
  responseTargetTurnKey: string;
}): boolean {
  if (params.aborted) return false;
  if (params.activeSeq !== params.responseSeq) return false;
  if (params.activeTargetTurnKey !== params.responseTargetTurnKey) return false;
  return true;
}

/**
 * Pure transition when a finalized utterance is locally classified as
 * non-evaluating (`shouldEvaluate === false`). Preserves existing suggestions
 * and any in-flight evaluation while the existing target remains open/valid
 * (e.g., pure filler or a single listener backchannel), and clears/aborts when
 * the utterance closes, abandons, resolves, or expires that target.
 */
export function resolveSuppressedUtteranceState(params: {
  prev: SuggestionViewSnapshot;
  activeRequestTurnKey: string | null;
  latestTurn: ConversationTurn;
  priorTurns: ConversationTurn[];
  utterances: FinalizedUtterance[];
  assessment: OpportunityAssessment;
  targetTurnOverride?: SuggestionTargetTurn;
}): {
  preserveExistingTarget: boolean;
  shouldAbortActiveRequest: boolean;
  nextView: SuggestionViewSnapshot;
} {
  const activeAnchorKey =
    params.activeRequestTurnKey ?? params.prev.suggestionsTurn?.turnKey ?? null;
  const hasActiveTarget =
    activeAnchorKey !== null &&
    (params.prev.status === "evaluating" || params.prev.suggestions.length > 0);
  const speechAct = params.assessment.speechAct;
  const closesExplicitly =
    params.latestTurn.role === "user" ||
    speechAct === "abandoned_question" ||
    speechAct === "closure_abandonment" ||
    speechAct === "self_answered_question";

  let preserveExistingTarget = false;
  if (hasActiveTarget && !closesExplicitly) {
    if (speechAct === "pure_filler") {
      preserveExistingTarget = true;
    } else {
      const promptAfter = deriveOpenPromptState([
        ...params.priorTurns,
        params.latestTurn,
      ]);
      preserveExistingTarget =
        promptAfter.activePromptTurn?.turnKey === activeAnchorKey;
    }
  }

  if (preserveExistingTarget) {
    return {
      preserveExistingTarget: true,
      shouldAbortActiveRequest: false,
      nextView: params.prev,
    };
  }

  const localTarget =
    params.targetTurnOverride ??
    createSuggestionTargetTurn(params.latestTurn, params.utterances);
  return {
    preserveExistingTarget: false,
    shouldAbortActiveRequest: true,
    nextView: {
      ...params.prev,
      status: "no_opportunity",
      targetTurn: localTarget,
      suggestionsTurn: null,
      suggestions: [],
      opportunityReason: params.assessment.reason,
      error: null,
      uncertaintyLevel: null,
      uncertaintyReason: null,
      requiresClarification: false,
      clarificationPrompt: null,
    },
  };
}

/**
 * Pure transition when confirming a selected/edited draft: clears displayed
 * suggestions and aborts an in-flight request only if the confirmed draft
 * answers that active target, while leaving newer unrelated targets intact.
 */
export function resolveConfirmedDraftView(params: {
  prev: SuggestionViewSnapshot;
  activeRequestTurnKey: string | null;
  answeredTurnKey: string | null;
}): {
  shouldClearAnsweredSuggestions: boolean;
  shouldAbortActiveRequest: boolean;
  nextView: SuggestionViewSnapshot;
} {
  const matchesDisplayedSuggestions =
    params.answeredTurnKey !== null &&
    targetTurnReferencesUtterance(
      params.prev.suggestionsTurn,
      params.answeredTurnKey,
    );
  const matchesActiveRequest =
    params.answeredTurnKey !== null &&
    (params.activeRequestTurnKey === params.answeredTurnKey ||
      (params.activeRequestTurnKey === params.prev.targetTurn?.turnKey &&
        targetTurnReferencesUtterance(
          params.prev.targetTurn,
          params.answeredTurnKey,
        )));
  const shouldClearAnsweredSuggestions =
    matchesDisplayedSuggestions || matchesActiveRequest;

  if (!shouldClearAnsweredSuggestions) {
    return {
      shouldClearAnsweredSuggestions: false,
      shouldAbortActiveRequest: false,
      nextView: {
        ...params.prev,
        selectedResponse: null,
        selectedDraftTargetTurn: null,
      },
    };
  }

  return {
    shouldClearAnsweredSuggestions: true,
    shouldAbortActiveRequest: matchesActiveRequest,
    nextView: {
      ...params.prev,
      status: "no_opportunity",
      suggestionsTurn: null,
      suggestions: [],
      opportunityReason: "Reply confirmed and added to conversation history.",
      error: null,
      selectedResponse: null,
      selectedDraftTargetTurn: null,
      uncertaintyLevel: null,
      uncertaintyReason: null,
      requiresClarification: false,
      clarificationPrompt: null,
    },
  };
}

/**
 * Pure transition for toggling (or undoing) manual speaker attribution on a
 * finalized utterance without mutating raw transcript text.
 */
export function applySpeakerRoleOverride(params: {
  utterance: FinalizedUtterance;
  utterances: FinalizedUtterance[];
  userTurns: ConversationTurn[];
  roleOverrides: SpeakerRoleOverrides;
  utteranceModes?: UtteranceCaptureModes;
  activeMode?: SuggestionMode;
  replacedUtteranceKeys?: ReadonlySet<string>;
  contextSummary: ConversationContextSummary | null;
  view: SuggestionViewSnapshot;
  activeRequestTurnKey: string | null;
}): {
  nextRole: ConversationRole;
  nextRoleOverrides: SpeakerRoleOverrides;
  allTurns: ConversationTurn[];
  nextContextSummary: ConversationContextSummary | null;
  shouldCancelActiveRequest: boolean;
  shouldClearStagedDraft: boolean;
  nextView: SuggestionViewSnapshot;
} {
  const captureMode: SuggestionMode =
    params.utteranceModes?.[params.utterance.id] ??
    params.activeMode ??
    "reply";
  const defaultRole: ConversationRole =
    captureMode === "reconstruct" ? "user" : "speaker";
  const currentRole: ConversationRole =
    params.roleOverrides[params.utterance.id] ?? defaultRole;
  const nextRole: ConversationRole =
    currentRole === "user" ? "speaker" : "user";

  const nextRoleOverrides: SpeakerRoleOverrides = { ...params.roleOverrides };
  if (nextRole === defaultRole) {
    delete nextRoleOverrides[params.utterance.id];
  } else {
    nextRoleOverrides[params.utterance.id] = nextRole;
  }

  const allTurns = buildAllFinalTurns(
    params.utterances,
    params.userTurns,
    nextRoleOverrides,
    params.utteranceModes,
    params.replacedUtteranceKeys,
    params.activeMode ?? "reply",
  );
  const changedTurn = allTurns.find((t) => t.turnKey === params.utterance.id);
  const nextContextSummary = changedTurn
    ? reconcileContextSummaryForRoleChange(
        params.contextSummary,
        changedTurn,
        allTurns,
      )
    : params.contextSummary;

  const activeRequestMatchesGroup =
    params.activeRequestTurnKey !== null &&
    (params.activeRequestTurnKey === params.utterance.id ||
      (params.activeRequestTurnKey === params.view.targetTurn?.turnKey &&
        targetTurnReferencesUtterance(
          params.view.targetTurn,
          params.utterance.id,
        )));

  const targetsOverriddenTurn =
    activeRequestMatchesGroup ||
    targetTurnReferencesUtterance(params.view.targetTurn, params.utterance.id) ||
    targetTurnReferencesUtterance(
      params.view.suggestionsTurn,
      params.utterance.id,
    );

  const expectedEvalRole: ConversationRole =
    (params.activeMode ?? "reply") === "reconstruct" ? "user" : "speaker";
  const movedAwayFromEvaluatedRole = nextRole !== expectedEvalRole;

  const shouldCancelActiveRequest =
    movedAwayFromEvaluatedRole && targetsOverriddenTurn;
  const shouldClearStagedDraft =
    movedAwayFromEvaluatedRole &&
    targetTurnReferencesUtterance(
      params.view.selectedDraftTargetTurn,
      params.utterance.id,
    );

  let nextView = params.view;
  if (shouldCancelActiveRequest) {
    nextView = {
      ...nextView,
      status: "no_opportunity",
      targetTurn: createSuggestionTargetTurn(
        {
          turnKey: params.utterance.id,
          text: params.utterance.text,
          timestamp: params.utterance.timestamp,
        },
        params.utterances,
      ),
      suggestionsTurn: null,
      suggestions: [],
      opportunityReason:
        nextRole === "user"
          ? "Turn marked as your own speech."
          : "Turn marked as partner speech.",
      error: null,
      uncertaintyLevel: null,
      uncertaintyReason: null,
      requiresClarification: false,
      clarificationPrompt: null,
    };
  }
  if (shouldClearStagedDraft) {
    nextView = {
      ...nextView,
      selectedResponse: null,
      selectedDraftTargetTurn: null,
    };
  }

  return {
    nextRole,
    nextRoleOverrides,
    allTurns,
    nextContextSummary,
    shouldCancelActiveRequest,
    shouldClearStagedDraft,
    nextView,
  };
}

function formatClockTime(date: Date): string {
  return date.toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
  });
}

export function useResponseSuggestions({
  utterances,
  partialTranscript,
  listeningStatus,
  getContinuationGroupAudio,
}: UseResponseSuggestionsParams) {
  const [mode, setModeState] = useState<SuggestionMode>("reply");
  const [userTurns, setUserTurns] = useState<ConversationTurn[]>([]);
  const [roleOverrides, setRoleOverrides] = useState<SpeakerRoleOverrides>({});
  const [utteranceModes, setUtteranceModes] = useState<UtteranceCaptureModes>({});
  const [reconstructedTurnReplacements, setReconstructedTurnReplacements] =
    useState<ReconstructedTurnReplacements>({});
  const [status, setStatus] = useState<SuggestionStatus>("idle");
  const [targetTurn, setTargetTurn] = useState<SuggestionTargetTurn | null>(
    null,
  );
  const [suggestionsTurn, setSuggestionsTurn] =
    useState<SuggestionTargetTurn | null>(null);
  const [contextSummary, setContextSummary] =
    useState<ConversationContextSummary | null>(null);
  const [opportunityReason, setOpportunityReason] = useState<string | null>(
    null,
  );
  const [suggestions, setSuggestions] = useState<SuggestedResponse[]>([]);
  const [uncertaintyLevel, setUncertaintyLevel] =
    useState<ReconstructionUncertaintyLevel | null>(null);
  const [uncertaintyReason, setUncertaintyReason] = useState<string | null>(
    null,
  );
  const [requiresClarification, setRequiresClarification] = useState(false);
  const [clarificationPrompt, setClarificationPrompt] = useState<string | null>(
    null,
  );
  const [selectedResponse, setSelectedResponse] = useState<string | null>(null);
  const [selectedDraftTargetTurn, setSelectedDraftTargetTurn] =
    useState<SuggestionTargetTurn | null>(null);
  const [lastConfirmedResponse, setLastConfirmedResponse] = useState<
    string | null
  >(null);
  const [error, setError] = useState<SuggestionError | null>(null);
  const [stabilizedEarlySignal, setStabilizedEarlySignal] =
    useState<EarlyOpportunitySignal>("none");

  const processedSignaturesRef = useRef<Map<string, string>>(new Map());
  const summarizedTurnSignaturesRef = useRef<Map<string, string>>(new Map());
  const draftGuardRef = useRef(createDraftGuard());
  const abortControllerRef = useRef<AbortController | null>(null);
  const requestSeqRef = useRef(0);
  const activeRequestTurnKeyRef = useRef<string | null>(null);
  const activeRequestSignatureRef = useRef<string | null>(null);

  const pendingBufferRef = useRef<ContinuationBuffer | null>(null);
  const bufferTimerRef = useRef<number | null>(null);
  const assembledGroupsRef = useRef<ContinuationAssemblyGroup[]>([]);
  const recentUnitRef = useRef<RecentEvaluatedUnit | null>(null);
  const prevListeningStatusRef = useRef<ListeningStatus | undefined>(
    listeningStatus,
  );

  const modeRef = useRef(mode);
  modeRef.current = mode;
  const getContinuationGroupAudioRef = useRef(getContinuationGroupAudio);
  getContinuationGroupAudioRef.current = getContinuationGroupAudio;
  const partialTranscriptRef = useRef(partialTranscript);
  partialTranscriptRef.current = partialTranscript;
  const utterancesRef = useRef(utterances);
  utterancesRef.current = utterances;
  const userTurnsRef = useRef(userTurns);
  userTurnsRef.current = userTurns;
  const roleOverridesRef = useRef(roleOverrides);
  roleOverridesRef.current = roleOverrides;
  const utteranceModesRef = useRef(utteranceModes);
  utteranceModesRef.current = utteranceModes;
  const reconstructedTurnReplacementsRef = useRef(reconstructedTurnReplacements);
  reconstructedTurnReplacementsRef.current = reconstructedTurnReplacements;
  const suggestionsRef = useRef(suggestions);
  suggestionsRef.current = suggestions;
  const targetTurnRef = useRef(targetTurn);
  targetTurnRef.current = targetTurn;
  const suggestionsTurnRef = useRef(suggestionsTurn);
  suggestionsTurnRef.current = suggestionsTurn;
  const statusRef = useRef(status);
  statusRef.current = status;
  const opportunityReasonRef = useRef(opportunityReason);
  opportunityReasonRef.current = opportunityReason;
  const errorRef = useRef(error);
  errorRef.current = error;
  const selectedResponseRef = useRef(selectedResponse);
  selectedResponseRef.current = selectedResponse;
  const selectedDraftTargetTurnRef = useRef(selectedDraftTargetTurn);
  selectedDraftTargetTurnRef.current = selectedDraftTargetTurn;
  const contextSummaryRef = useRef(contextSummary);
  contextSummaryRef.current = contextSummary;
  const uncertaintyLevelRef = useRef(uncertaintyLevel);
  uncertaintyLevelRef.current = uncertaintyLevel;
  const uncertaintyReasonRef = useRef(uncertaintyReason);
  uncertaintyReasonRef.current = uncertaintyReason;
  const requiresClarificationRef = useRef(requiresClarification);
  requiresClarificationRef.current = requiresClarification;
  const clarificationPromptRef = useRef(clarificationPrompt);
  clarificationPromptRef.current = clarificationPrompt;

  const replacedUtteranceKeys = useMemo(() => {
    const keys = new Set<string>();
    for (const replacedList of Object.values(reconstructedTurnReplacements)) {
      for (const k of replacedList) {
        keys.add(k);
      }
    }
    return keys;
  }, [reconstructedTurnReplacements]);
  const replacedUtteranceKeysRef = useRef(replacedUtteranceKeys);
  replacedUtteranceKeysRef.current = replacedUtteranceKeys;

  const allFinalTurns = useMemo(
    () =>
      buildAllFinalTurns(
        utterances,
        userTurns,
        roleOverrides,
        utteranceModes,
        replacedUtteranceKeys,
        mode,
      ),
    [utterances, userTurns, roleOverrides, utteranceModes, replacedUtteranceKeys, mode],
  );
  const allFinalTurnsRef = useRef(allFinalTurns);
  allFinalTurnsRef.current = allFinalTurns;

  const immediateLiveContext = useMemo(
    () =>
      buildLiveConversationContext(
        utterances,
        userTurns,
        partialTranscript,
        roleOverrides,
        utteranceModes,
        replacedUtteranceKeys,
        mode,
      ),
    [
      utterances,
      userTurns,
      partialTranscript,
      roleOverrides,
      utteranceModes,
      replacedUtteranceKeys,
      mode,
    ],
  );

  useEffect(() => {
    if (!immediateLiveContext.hasActivePartial) {
      setStabilizedEarlySignal("none");
      return;
    }

    const candidateSignal = classifyPartialSignal(
      immediateLiveContext.activePartialText,
    );
    const timer = window.setTimeout(() => {
      setStabilizedEarlySignal(candidateSignal);
    }, EARLY_ASSESSMENT_DEBOUNCE_MS);

    return () => {
      window.clearTimeout(timer);
    };
  }, [
    immediateLiveContext.hasActivePartial,
    immediateLiveContext.activePartialText,
  ]);

  const liveContext = useMemo(
    () => ({
      ...immediateLiveContext,
      earlySignal: immediateLiveContext.hasActivePartial
        ? stabilizedEarlySignal
        : "none",
    }),
    [immediateLiveContext, stabilizedEarlySignal],
  );

  const requestSuggestions = useCallback(
    async (
      history: ConversationTurn[],
      latestFinalUtterance: ConversationTurn,
      forceSuggest: boolean,
      targetTurnOverride?: SuggestionTargetTurn,
      requestModeOverride?: SuggestionMode,
    ) => {
      const requestMode: SuggestionMode =
        requestModeOverride ?? modeRef.current;
      const requestSignature = `${requestMode}::${latestFinalUtterance.turnKey}::${latestFinalUtterance.text.trim()}`;

      if (
        !forceSuggest &&
        statusRef.current === "evaluating" &&
        activeRequestTurnKeyRef.current === latestFinalUtterance.turnKey &&
        activeRequestSignatureRef.current === requestSignature
      ) {
        return;
      }

      abortControllerRef.current?.abort();
      const controller = new AbortController();
      abortControllerRef.current = controller;
      const mySeq = ++requestSeqRef.current;
      activeRequestTurnKeyRef.current = latestFinalUtterance.turnKey;
      activeRequestSignatureRef.current = requestSignature;

      const nextTargetTurn =
        targetTurnOverride ??
        createSuggestionTargetTurn(
          latestFinalUtterance,
          utterancesRef.current,
        );

      const evaluatingView = beginSuggestionEvaluationState(
        {
          status: statusRef.current,
          targetTurn: targetTurnRef.current,
          suggestionsTurn: suggestionsTurnRef.current,
          suggestions: suggestionsRef.current,
          opportunityReason: opportunityReasonRef.current,
          error: errorRef.current,
          selectedResponse: selectedResponseRef.current,
          selectedDraftTargetTurn: selectedDraftTargetTurnRef.current,
        },
        nextTargetTurn,
      );

      targetTurnRef.current = evaluatingView.targetTurn;
      suggestionsTurnRef.current = evaluatingView.suggestionsTurn;
      suggestionsRef.current = evaluatingView.suggestions;
      opportunityReasonRef.current = evaluatingView.opportunityReason;
      statusRef.current = evaluatingView.status;
      errorRef.current = evaluatingView.error;
      uncertaintyLevelRef.current = null;
      uncertaintyReasonRef.current = null;
      requiresClarificationRef.current = false;
      clarificationPromptRef.current = null;

      setTargetTurn(evaluatingView.targetTurn);
      setSuggestionsTurn(evaluatingView.suggestionsTurn);
      setSuggestions(evaluatingView.suggestions);
      setOpportunityReason(evaluatingView.opportunityReason);
      setStatus(evaluatingView.status);
      setError(evaluatingView.error);
      setUncertaintyLevel(null);
      setUncertaintyReason(null);
      setRequiresClarification(false);
      setClarificationPrompt(null);

      try {
        const { response, contentType, rawText } =
          await fetchSuggestionsFromServer({
            mode: requestMode,
            history,
            latestFinalUtterance,
            activePartialText: partialTranscriptRef.current,
            previousContextSummary: contextSummaryRef.current,
            forceSuggest,
            signal: controller.signal,
          });

        if (
          !isSuggestionResponseCurrent({
            aborted: controller.signal.aborted,
            activeSeq: requestSeqRef.current,
            responseSeq: mySeq,
            activeTargetTurnKey: activeRequestTurnKeyRef.current,
            responseTargetTurnKey: latestFinalUtterance.turnKey,
          })
        ) {
          return;
        }

        const parsedResult = parseSuggestionHttpResponse(
          response.status,
          response.ok,
          contentType,
          rawText,
          {
            redirected: response.redirected,
            responseType: response.type,
          },
        );

        if (parsedResult.kind === "error") {
          console.error("[suggestions] response error", {
            code: parsedResult.error.code,
            status: response.status,
            redirected: response.redirected,
            responseType: response.type,
            contentType,
          });
          activeRequestTurnKeyRef.current = null;
          activeRequestSignatureRef.current = null;
          errorRef.current = parsedResult.error;
          suggestionsRef.current = [];
          suggestionsTurnRef.current = null;
          targetTurnRef.current = nextTargetTurn;
          statusRef.current = "error";
          setError(parsedResult.error);
          setSuggestions([]);
          setSuggestionsTurn(null);
          setTargetTurn(nextTargetTurn);
          setStatus("error");
          return;
        }

        activeRequestTurnKeyRef.current = null;
        activeRequestSignatureRef.current = null;
        for (const sentTurn of history) {
          summarizedTurnSignaturesRef.current.set(sentTurn.turnKey, sentTurn.text);
        }
        summarizedTurnSignaturesRef.current.set(
          latestFinalUtterance.turnKey,
          latestFinalUtterance.text,
        );

        const skipSpeculativeClarificationContext =
          requestMode === "reconstruct" &&
          parsedResult.kind === "ready" &&
          Boolean(parsedResult.requiresClarification) &&
          parsedResult.suggestions.length === 0;

        let nextSummary: ConversationContextSummary | null =
          skipSpeculativeClarificationContext
            ? contextSummaryRef.current
            : (parsedResult.context ?? contextSummaryRef.current);
        const bufferedKeys = new Set(
          (pendingBufferRef.current?.turns ?? []).map((t) => t.turnKey),
        );
        const evaluationTurns = buildEvaluationTurns(
          allFinalTurnsRef.current,
          assembledGroupsRef.current,
        );
        for (const turn of evaluationTurns) {
          if (bufferedKeys.has(turn.turnKey)) continue;
          // Do not promote unconfirmed user ASR text as verified context
          if (turn.role === "user" && !turn.turnKey.startsWith("user:")) {
            continue;
          }
          if (summarizedTurnSignaturesRef.current.get(turn.turnKey) !== turn.text) {
            nextSummary = syncContextSummaryWithTurn(nextSummary, turn);
          }
        }
        if (nextSummary) {
          contextSummaryRef.current = nextSummary;
          setContextSummary(nextSummary);
        }

        targetTurnRef.current = nextTargetTurn;
        opportunityReasonRef.current = parsedResult.reason;
        setTargetTurn(nextTargetTurn);
        setOpportunityReason(parsedResult.reason);

        if (parsedResult.kind === "ready") {
          const nextUncertaintyLevel = parsedResult.uncertaintyLevel ?? null;
          const nextUncertaintyReason = parsedResult.uncertaintyReason ?? null;
          const nextRequiresClarification = Boolean(
            parsedResult.requiresClarification,
          );
          const nextClarificationPrompt =
            parsedResult.clarificationPrompt ?? null;

          suggestionsRef.current = parsedResult.suggestions;
          suggestionsTurnRef.current = nextTargetTurn;
          statusRef.current = "ready";
          uncertaintyLevelRef.current = nextUncertaintyLevel;
          uncertaintyReasonRef.current = nextUncertaintyReason;
          requiresClarificationRef.current = nextRequiresClarification;
          clarificationPromptRef.current = nextClarificationPrompt;

          setSuggestions(parsedResult.suggestions);
          setSuggestionsTurn(nextTargetTurn);
          setStatus("ready");
          setUncertaintyLevel(nextUncertaintyLevel);
          setUncertaintyReason(nextUncertaintyReason);
          setRequiresClarification(nextRequiresClarification);
          setClarificationPrompt(nextClarificationPrompt);
        } else {
          suggestionsRef.current = [];
          suggestionsTurnRef.current = null;
          statusRef.current = "no_opportunity";
          uncertaintyLevelRef.current = null;
          uncertaintyReasonRef.current = null;
          requiresClarificationRef.current = false;
          clarificationPromptRef.current = null;

          setSuggestions([]);
          setSuggestionsTurn(null);
          setStatus("no_opportunity");
          setUncertaintyLevel(null);
          setUncertaintyReason(null);
          setRequiresClarification(false);
          setClarificationPrompt(null);
        }
      } catch (err) {
        if (
          (err as { name?: string })?.name === "AbortError" ||
          !isSuggestionResponseCurrent({
            aborted: controller.signal.aborted,
            activeSeq: requestSeqRef.current,
            responseSeq: mySeq,
            activeTargetTurnKey: activeRequestTurnKeyRef.current,
            responseTargetTurnKey: latestFinalUtterance.turnKey,
          })
        ) {
          return;
        }
        activeRequestTurnKeyRef.current = null;
        activeRequestSignatureRef.current = null;
        const networkError: SuggestionError = {
          code: "NETWORK_ERROR",
          message:
            err instanceof Error
              ? `Network error: ${err.message}`
              : "Could not reach the suggestion service.",
        };
        errorRef.current = networkError;
        suggestionsRef.current = [];
        suggestionsTurnRef.current = null;
        targetTurnRef.current = nextTargetTurn;
        statusRef.current = "error";
        setError(networkError);
        setSuggestions([]);
        setSuggestionsTurn(null);
        setTargetTurn(nextTargetTurn);
        setStatus("error");
      } finally {
        if (abortControllerRef.current === controller) {
          abortControllerRef.current = null;
        }
      }
    },
    [],
  );

  const clearBufferTimer = useCallback(() => {
    if (bufferTimerRef.current !== null) {
      window.clearTimeout(bufferTimerRef.current);
      bufferTimerRef.current = null;
    }
  }, []);

  const evaluateAssembledTurns = useCallback(
    (
      turns: ConversationTurn[],
      options?: { invalidatedPreviousTurnKey?: string | null },
    ) => {
      if (turns.length === 0) return;

      const tailTurn = turns[turns.length - 1];
      const contributingKeys = turns.map((t) => t.turnKey);
      const evalMode: SuggestionMode =
        utteranceModesRef.current[tailTurn.turnKey] ?? modeRef.current;

      if (turns.length > 1) {
        const keySet = new Set(contributingKeys);
        assembledGroupsRef.current = [
          ...assembledGroupsRef.current.filter(
            (g) =>
              !g.contributingTurnKeys.some((k) => keySet.has(k)) &&
              !keySet.has(g.targetTurnKey),
          ),
          {
            targetTurnKey: tailTurn.turnKey,
            contributingTurnKeys: contributingKeys,
            role: tailTurn.role,
          },
        ];
        for (const key of contributingKeys) {
          summarizedTurnSignaturesRef.current.delete(key);
        }
      }

      if (options?.invalidatedPreviousTurnKey) {
        const prevKey = options.invalidatedPreviousTurnKey;
        const stagedGuardTarget =
          draftGuardRef.current.getCurrent()?.targetTurn ?? null;
        if (
          targetTurnReferencesUtterance(
            selectedDraftTargetTurnRef.current,
            prevKey,
          ) ||
          targetTurnReferencesUtterance(stagedGuardTarget, prevKey)
        ) {
          draftGuardRef.current.clear();
          selectedResponseRef.current = null;
          selectedDraftTargetTurnRef.current = null;
          setSelectedResponse(null);
          setSelectedDraftTargetTurn(null);
        }
        summarizedTurnSignaturesRef.current.delete(prevKey);
      }

      const activeEvalRole: ConversationRole =
        evalMode === "reconstruct" ? "user" : "speaker";
      if (
        tailTurn.role === activeEvalRole &&
        !tailTurn.turnKey.startsWith("user:")
      ) {
        recentUnitRef.current = {
          turns,
          arrivedAtMs: Date.now(),
        };
      }

      const evaluationTurns = buildEvaluationTurns(
        allFinalTurnsRef.current,
        assembledGroupsRef.current,
      );
      const targetIndex = evaluationTurns.findIndex(
        (t) => t.turnKey === tailTurn.turnKey,
      );
      const effectiveTurns =
        targetIndex !== -1
          ? evaluationTurns.slice(0, targetIndex + 1)
          : [...evaluationTurns, tailTurn];

      const fallbackAcoustic =
        targetIndex === -1 ? mergeAcousticMetadata(turns) : undefined;
      const resolvedTailTurn: ConversationTurn =
        targetIndex !== -1
          ? evaluationTurns[targetIndex]
          : {
              ...tailTurn,
              text: assembleContinuationTexts(turns.map((t) => t.text)),
              ...(fallbackAcoustic ? { acousticMetadata: fallbackAcoustic } : {}),
            };
      const priorTurns = effectiveTurns.slice(0, -1);

      const assessment =
        evalMode === "reconstruct"
          ? assessReconstructionOpportunity(resolvedTailTurn)
          : assessResponseOpportunity(resolvedTailTurn, priorTurns);
      const targetMeta = buildTargetTurnFromGroup(turns, utterancesRef.current);

      if (!assessment.shouldEvaluate) {
        const currentView: SuggestionViewSnapshot = {
          status: statusRef.current,
          targetTurn: targetTurnRef.current,
          suggestionsTurn: suggestionsTurnRef.current,
          suggestions: suggestionsRef.current,
          opportunityReason: opportunityReasonRef.current,
          error: errorRef.current,
          selectedResponse: selectedResponseRef.current,
          selectedDraftTargetTurn: selectedDraftTargetTurnRef.current,
        };

        const suppressed = resolveSuppressedUtteranceState({
          prev: currentView,
          activeRequestTurnKey: activeRequestTurnKeyRef.current,
          latestTurn: resolvedTailTurn,
          priorTurns,
          utterances: utterancesRef.current,
          assessment,
          targetTurnOverride: targetMeta,
        });

        if (!suppressed.preserveExistingTarget) {
          if (suppressed.shouldAbortActiveRequest) {
            requestSeqRef.current += 1;
            activeRequestTurnKeyRef.current = null;
            abortControllerRef.current?.abort();
          }

          errorRef.current = suppressed.nextView.error;
          targetTurnRef.current = suppressed.nextView.targetTurn;
          suggestionsTurnRef.current = suppressed.nextView.suggestionsTurn;
          suggestionsRef.current = suppressed.nextView.suggestions;
          opportunityReasonRef.current = suppressed.nextView.opportunityReason;
          statusRef.current = suppressed.nextView.status;
          uncertaintyLevelRef.current = null;
          uncertaintyReasonRef.current = null;
          requiresClarificationRef.current = false;
          clarificationPromptRef.current = null;

          setError(suppressed.nextView.error);
          setTargetTurn(suppressed.nextView.targetTurn);
          setSuggestionsTurn(suppressed.nextView.suggestionsTurn);
          setSuggestions(suppressed.nextView.suggestions);
          setOpportunityReason(suppressed.nextView.opportunityReason);
          setStatus(suppressed.nextView.status);
          setUncertaintyLevel(null);
          setUncertaintyReason(null);
          setRequiresClarification(false);
          setClarificationPrompt(null);
        }

        if (
          !(
            resolvedTailTurn.role === "user" &&
            !resolvedTailTurn.turnKey.startsWith("user:")
          )
        ) {
          const synced = syncContextSummaryWithTurn(
            contextSummaryRef.current,
            resolvedTailTurn,
          );
          if (synced !== contextSummaryRef.current) {
            contextSummaryRef.current = synced;
            setContextSummary(synced);
          }
        }
        return;
      }

      const historyForRequest = buildHistoryForSuggestionRequest(
        effectiveTurns,
        summarizedTurnSignaturesRef.current,
        { hasContextSummary: Boolean(contextSummaryRef.current) },
      );
      void requestSuggestions(
        historyForRequest,
        resolvedTailTurn,
        false,
        targetMeta,
        evalMode,
      );
    },
    [requestSuggestions],
  );

  const flushPendingBuffer = useCallback(() => {
    clearBufferTimer();
    const buffered = pendingBufferRef.current;
    if (!buffered || buffered.turns.length === 0) {
      pendingBufferRef.current = null;
      return;
    }
    pendingBufferRef.current = null;
    evaluateAssembledTurns(buffered.turns);
  }, [clearBufferTimer, evaluateAssembledTurns]);

  const scheduleBufferFlush = useCallback(
    (buffer: ContinuationBuffer, waitMs: number) => {
      clearBufferTimer();
      pendingBufferRef.current = buffer;

      const onTimeout = () => {
        bufferTimerRef.current = null;
        const currentBuffer = pendingBufferRef.current;
        if (!currentBuffer) return;

        const nowMs = Date.now();
        const hasActivePartial = partialTranscriptRef.current.trim().length > 0;
        const extendedWait = hasActivePartial
          ? computeContinuationWaitMs(currentBuffer, nowMs, {
              hasActivePartial: true,
            })
          : 0;

        if (extendedWait > 0) {
          bufferTimerRef.current = window.setTimeout(onTimeout, extendedWait);
          return;
        }

        pendingBufferRef.current = null;
        evaluateAssembledTurns(currentBuffer.turns);
      };

      bufferTimerRef.current = window.setTimeout(onTimeout, Math.max(0, waitMs));
    },
    [clearBufferTimer, evaluateAssembledTurns],
  );

  // Flush any pending continuation group when microphone stops or restarts.
  useEffect(() => {
    const prev = prevListeningStatusRef.current;
    prevListeningStatusRef.current = listeningStatus;

    if (shouldFlushBufferOnListeningTransition(prev, listeningStatus)) {
      flushPendingBuffer();
    } else if (
      (prev === "idle" || prev === "error" || prev === "stopping") &&
      (listeningStatus === "requesting_permission" ||
        listeningStatus === "connecting" ||
        listeningStatus === "listening")
    ) {
      recentUnitRef.current = null;
    }
  }, [listeningStatus, flushPendingBuffer]);

  // Finalized utterances are the primary trigger for continuation buffering and evaluation.
  useEffect(() => {
    if (utterances.length === 0) {
      return;
    }

    // Ensure every finalized utterance in the array has an explicit capture mode
    // before synchronously evaluating or updating refs, preventing complete
    // sentences from transiently falling back to partner ("speaker") speech.
    let modesChanged = false;
    let nextModes = utteranceModesRef.current;
    for (const u of utterances) {
      if (!nextModes[u.id]) {
        if (!modesChanged) {
          nextModes = { ...nextModes };
          modesChanged = true;
        }
        nextModes[u.id] = modeRef.current;
      }
    }
    if (modesChanged) {
      utteranceModesRef.current = nextModes;
      setUtteranceModes(nextModes);
    }

    // Synchronously refresh allFinalTurnsRef so immediate flush_now evaluations
    // in the same effect cycle see the up-to-date capture mode and role.
    allFinalTurnsRef.current = buildAllFinalTurns(
      utterances,
      userTurnsRef.current,
      roleOverridesRef.current,
      utteranceModesRef.current,
      replacedUtteranceKeysRef.current,
      modeRef.current,
    );

    const latest = utterances[utterances.length - 1];
    const normalizedText = latest.text.trim();
    if (!normalizedText) {
      return;
    }

    const previousSignature = processedSignaturesRef.current.get(latest.id);
    if (previousSignature === normalizedText) {
      return;
    }
    processedSignaturesRef.current.set(latest.id, normalizedText);

    const captureMode: SuggestionMode =
      utteranceModesRef.current[latest.id] ?? modeRef.current;

    const defaultRole: ConversationRole =
      captureMode === "reconstruct" ? "user" : "speaker";
    const latestRole: ConversationRole =
      roleOverridesRef.current[latest.id] ?? defaultRole;

    const latestFinalTurn: ConversationTurn = {
      turnKey: latest.id,
      role: latestRole,
      text: normalizedText,
      timestamp: latest.timestamp,
      isFinal: true,
      ...(latest.acousticMetadata
        ? { acousticMetadata: latest.acousticMetadata }
        : {}),
    };

    // If AssemblyAI re-emitted the same turn_order with formatting punctuation,
    // update any matching entry inside the pending buffer or recent unit in place.
    if (
      pendingBufferRef.current?.turns.some((t) => t.turnKey === latest.id)
    ) {
      const updatedTurns = pendingBufferRef.current.turns.map((t) =>
        t.turnKey === latest.id ? latestFinalTurn : t,
      );
      const updatedBuffer: ContinuationBuffer = {
        ...pendingBufferRef.current,
        turns: updatedTurns,
      };
      const assembledBuffered = assembleContinuationTexts(
        updatedTurns.map((t) => t.text),
      );
      if (isUtteranceIncompleteForEvaluation(assembledBuffered)) {
        const waitRemaining = computeContinuationWaitMs(
          updatedBuffer,
          Date.now(),
          { hasActivePartial: partialTranscriptRef.current.trim().length > 0 },
        );
        if (waitRemaining > 0) {
          pendingBufferRef.current = updatedBuffer;
          return;
        }
      }
      clearBufferTimer();
      pendingBufferRef.current = null;
      evaluateAssembledTurns(updatedTurns);
      return;
    }
    if (recentUnitRef.current?.turns.some((t) => t.turnKey === latest.id)) {
      recentUnitRef.current = {
        ...recentUnitRef.current,
        turns: recentUnitRef.current.turns.map((t) =>
          t.turnKey === latest.id ? latestFinalTurn : t,
        ),
      };
    }

    const nowMs = Date.now();
    const recent = recentUnitRef.current;
    const recentTailKey = recent?.turns[recent.turns.length - 1]?.turnKey;
    const allTurnsNow = allFinalTurnsRef.current;
    const recentIdx = recentTailKey
      ? allTurnsNow.findIndex((t) => t.turnKey === recentTailKey)
      : -1;
    const latestIdx = allTurnsNow.findIndex((t) => t.turnKey === latest.id);
    const hasInterveningUserTurn =
      recentIdx !== -1 &&
      latestIdx > recentIdx + 1 &&
      allTurnsNow.slice(recentIdx + 1, latestIdx).some((t) =>
        captureMode === "reconstruct"
          ? t.role !== "user" || t.turnKey.startsWith("user:")
          : t.role === "user",
      );

    const step = stepContinuationBuffer({
      buffer: pendingBufferRef.current,
      recentUnit: recent,
      nextTurn: latestFinalTurn,
      nowMs,
      hasInterveningUserTurn,
      mode: captureMode,
    });

    switch (step.kind) {
      case "hold": {
        scheduleBufferFlush(step.buffer, step.waitMs);
        break;
      }
      case "ignore_filler_keep_buffer": {
        if (
          !(
            latestFinalTurn.role === "user" &&
            !latestFinalTurn.turnKey.startsWith("user:")
          )
        ) {
          const synced = syncContextSummaryWithTurn(
            contextSummaryRef.current,
            latestFinalTurn,
          );
          if (synced !== contextSummaryRef.current) {
            contextSummaryRef.current = synced;
            setContextSummary(synced);
          }
        }
        break;
      }
      case "flush_and_hold_next": {
        clearBufferTimer();
        pendingBufferRef.current = null;
        evaluateAssembledTurns(step.flushedTurns);
        scheduleBufferFlush(step.nextBuffer, step.waitMs);
        break;
      }
      case "flush_previous_then_evaluate_next": {
        clearBufferTimer();
        pendingBufferRef.current = null;
        evaluateAssembledTurns(step.flushedTurns);
        evaluateAssembledTurns([step.nextTurn]);
        break;
      }
      case "flush_now": {
        clearBufferTimer();
        pendingBufferRef.current = null;
        evaluateAssembledTurns(step.turnsToEvaluate, {
          invalidatedPreviousTurnKey: step.invalidatedPreviousTurnKey,
        });
        break;
      }
    }
  }, [
    utterances,
    clearBufferTimer,
    evaluateAssembledTurns,
    scheduleBufferFlush,
  ]);

  const selectSuggestion = useCallback((candidate: SuggestedResponse) => {
    const originatingTurn =
      suggestionsTurnRef.current ?? targetTurnRef.current ?? null;
    const staged = draftGuardRef.current.stage(
      candidate.id,
      candidate.text,
      originatingTurn,
    );
    if (!staged) return;
    setSelectedResponse(staged.text);
    setSelectedDraftTargetTurn(staged.targetTurn);
    setLastConfirmedResponse(null);
  }, []);

  const saveEditedSuggestion = useCallback(
    (candidateId: string, editedText: string) => {
      const originatingTurn =
        suggestionsTurnRef.current ??
        draftGuardRef.current.getCurrent()?.targetTurn ??
        targetTurnRef.current ??
        null;
      const staged = draftGuardRef.current.stage(
        candidateId,
        editedText,
        originatingTurn,
      );
      if (!staged) return;

      setSuggestions((prev) =>
        prev.map((item) =>
          item.id === candidateId ? { ...item, text: staged.text } : item,
        ),
      );
      setSelectedResponse(staged.text);
      setSelectedDraftTargetTurn(staged.targetTurn);
      setLastConfirmedResponse(null);
    },
    [],
  );

  const confirmSelectedResponse = useCallback((): ConversationTurn | null => {
    const stagedBeforeConsume = draftGuardRef.current.getCurrent();
    const targetTurnMeta =
      stagedBeforeConsume?.targetTurn ??
      selectedDraftTargetTurnRef.current ??
      suggestionsTurnRef.current ??
      targetTurnRef.current ??
      null;

    const lastUtteranceAnchor = [...allFinalTurnsRef.current]
      .reverse()
      .find((t) => !t.turnKey.startsWith("user:") && t.text.trim().length > 0);
    const fallbackAnchorKey =
      targetTurnMeta?.turnKey ?? lastUtteranceAnchor?.turnKey ?? "start";

    const answeredTurnKey =
      stagedBeforeConsume?.targetTurn?.turnKey ??
      selectedDraftTargetTurnRef.current?.turnKey ??
      (lastUtteranceAnchor ? fallbackAnchorKey : null);

    const confirmedTurn = draftGuardRef.current.consumeForConfirmation(
      fallbackAnchorKey,
      formatClockTime(new Date()),
    );
    if (!confirmedTurn) return null;

    const currentView: SuggestionViewSnapshot = {
      status: statusRef.current,
      targetTurn: targetTurnRef.current,
      suggestionsTurn: suggestionsTurnRef.current,
      suggestions: suggestionsRef.current,
      opportunityReason: opportunityReasonRef.current,
      error: errorRef.current,
      selectedResponse: selectedResponseRef.current,
      selectedDraftTargetTurn: selectedDraftTargetTurnRef.current,
    };

    const confirmedOutcome = resolveConfirmedDraftView({
      prev: currentView,
      activeRequestTurnKey: activeRequestTurnKeyRef.current,
      answeredTurnKey,
    });

    if (confirmedOutcome.shouldAbortActiveRequest) {
      requestSeqRef.current += 1;
      activeRequestTurnKeyRef.current = null;
      abortControllerRef.current?.abort();
    }

    const candidateKeysToReplace = (
      targetTurnMeta?.contributingTurnKeys?.length
        ? targetTurnMeta.contributingTurnKeys
        : answeredTurnKey
          ? [answeredTurnKey]
          : []
    ).filter(
      (key) =>
        !key.startsWith("user:") &&
        utteranceModesRef.current[key] === "reconstruct" &&
        roleOverridesRef.current[key] !== "speaker",
    );

    let replacedRawTexts: string[] = [];
    if (candidateKeysToReplace.length > 0) {
      const replaceSet = new Set(candidateKeysToReplace);
      replacedRawTexts = utterancesRef.current
        .filter((u) => replaceSet.has(u.id))
        .map((u) => u.text);

      const nextReplacements: ReconstructedTurnReplacements = {
        ...reconstructedTurnReplacementsRef.current,
        [confirmedTurn.turnKey]: candidateKeysToReplace,
      };
      reconstructedTurnReplacementsRef.current = nextReplacements;
      setReconstructedTurnReplacements(nextReplacements);

      const nextReplacedKeys = new Set(replacedUtteranceKeysRef.current);
      for (const k of candidateKeysToReplace) {
        nextReplacedKeys.add(k);
        summarizedTurnSignaturesRef.current.delete(k);
      }
      replacedUtteranceKeysRef.current = nextReplacedKeys;

      assembledGroupsRef.current = assembledGroupsRef.current.filter(
        (g) =>
          !replaceSet.has(g.targetTurnKey) &&
          !g.contributingTurnKeys.some((k) => replaceSet.has(k)),
      );
    }

    // Confirmed user response closes the merge boundary for subsequent speech.
    recentUnitRef.current = null;

    setUserTurns((prev) => [...prev, confirmedTurn]);
    setLastConfirmedResponse(confirmedTurn.text);
    summarizedTurnSignaturesRef.current.set(
      confirmedTurn.turnKey,
      confirmedTurn.text,
    );

    selectedResponseRef.current = confirmedOutcome.nextView.selectedResponse;
    selectedDraftTargetTurnRef.current =
      confirmedOutcome.nextView.selectedDraftTargetTurn;
    setSelectedResponse(confirmedOutcome.nextView.selectedResponse);
    setSelectedDraftTargetTurn(
      confirmedOutcome.nextView.selectedDraftTargetTurn,
    );

    if (confirmedOutcome.shouldClearAnsweredSuggestions) {
      statusRef.current = confirmedOutcome.nextView.status;
      suggestionsTurnRef.current = confirmedOutcome.nextView.suggestionsTurn;
      suggestionsRef.current = confirmedOutcome.nextView.suggestions;
      opportunityReasonRef.current =
        candidateKeysToReplace.length > 0
          ? "Confirmed intended message and updated conversation history."
          : confirmedOutcome.nextView.opportunityReason;
      errorRef.current = confirmedOutcome.nextView.error;
      uncertaintyLevelRef.current = null;
      uncertaintyReasonRef.current = null;
      requiresClarificationRef.current = false;
      clarificationPromptRef.current = null;

      setStatus(confirmedOutcome.nextView.status);
      setSuggestionsTurn(confirmedOutcome.nextView.suggestionsTurn);
      setSuggestions(confirmedOutcome.nextView.suggestions);
      setOpportunityReason(opportunityReasonRef.current);
      setError(confirmedOutcome.nextView.error);
      setUncertaintyLevel(null);
      setUncertaintyReason(null);
      setRequiresClarification(false);
      setClarificationPrompt(null);
    }

    const synced = syncContextSummaryWithTurn(
      contextSummaryRef.current,
      confirmedTurn,
      replacedRawTexts.length > 0 ? { replacedRawTexts } : undefined,
    );
    if (synced !== contextSummaryRef.current) {
      contextSummaryRef.current = synced;
      setContextSummary(synced);
    }

    return confirmedTurn;
  }, []);

  const rejectSuggestion = useCallback((candidateId: string) => {
    if (draftGuardRef.current.clearIfRejected(candidateId)) {
      selectedResponseRef.current = null;
      selectedDraftTargetTurnRef.current = null;
      setSelectedResponse(null);
      setSelectedDraftTargetTurn(null);
    }

    const remaining = suggestionsRef.current.filter(
      (item) => item.id !== candidateId,
    );
    suggestionsRef.current = remaining;
    setSuggestions(remaining);
    if (remaining.length === 0 && !requiresClarificationRef.current) {
      suggestionsTurnRef.current = null;
      statusRef.current = "no_opportunity";
      const reason =
        modeRef.current === "reconstruct"
          ? "All candidate interpretations were dismissed. Click Reconstruct Now to generate fresh options."
          : "All suggested options were dismissed. Click Suggest Replies Now to generate fresh options.";
      opportunityReasonRef.current = reason;
      setSuggestionsTurn(null);
      setStatus("no_opportunity");
      setOpportunityReason(reason);
    }
  }, []);

  const toggleUtteranceRole = useCallback(
    (utteranceId: string) => {
      const targetUtterance = utterancesRef.current.find(
        (u) => u.id === utteranceId,
      );
      if (!targetUtterance) return;

      const currentView: SuggestionViewSnapshot = {
        status: statusRef.current,
        targetTurn: targetTurnRef.current,
        suggestionsTurn: suggestionsTurnRef.current,
        suggestions: suggestionsRef.current,
        opportunityReason: opportunityReasonRef.current,
        error: errorRef.current,
        selectedResponse: selectedResponseRef.current,
        selectedDraftTargetTurn: selectedDraftTargetTurnRef.current,
      };

      const outcome = applySpeakerRoleOverride({
        utterance: targetUtterance,
        utterances: utterancesRef.current,
        userTurns: userTurnsRef.current,
        roleOverrides: roleOverridesRef.current,
        utteranceModes: utteranceModesRef.current,
        activeMode: modeRef.current,
        replacedUtteranceKeys: replacedUtteranceKeysRef.current,
        contextSummary: contextSummaryRef.current,
        view: currentView,
        activeRequestTurnKey: activeRequestTurnKeyRef.current,
      });

      roleOverridesRef.current = outcome.nextRoleOverrides;
      setRoleOverrides(outcome.nextRoleOverrides);

      const changedIndex = outcome.allTurns.findIndex(
        (t) => t.turnKey === utteranceId,
      );
      if (changedIndex !== -1) {
        for (const suffixTurn of outcome.allTurns.slice(changedIndex)) {
          summarizedTurnSignaturesRef.current.delete(suffixTurn.turnKey);
        }
      } else {
        summarizedTurnSignaturesRef.current.delete(utteranceId);
      }

      contextSummaryRef.current = outcome.nextContextSummary;
      setContextSummary(outcome.nextContextSummary);

      const brokenGroups = assembledGroupsRef.current.filter((g) =>
        g.contributingTurnKeys.includes(utteranceId),
      );
      if (brokenGroups.length > 0) {
        for (const grp of brokenGroups) {
          for (const key of grp.contributingTurnKeys) {
            summarizedTurnSignaturesRef.current.delete(key);
          }
        }
        assembledGroupsRef.current = assembledGroupsRef.current.filter(
          (g) => !g.contributingTurnKeys.includes(utteranceId),
        );
      }

      if (recentUnitRef.current?.turns.some((t) => t.turnKey === utteranceId)) {
        recentUnitRef.current = null;
      }

      const activeMode = modeRef.current;
      const expectedEvalRole: ConversationRole =
        activeMode === "reconstruct" ? "user" : "speaker";
      const movedAwayFromEvaluatedRole = outcome.nextRole !== expectedEvalRole;

      let removedFromPendingBuffer = false;
      if (
        movedAwayFromEvaluatedRole &&
        pendingBufferRef.current?.turns.some((t) => t.turnKey === utteranceId)
      ) {
        removedFromPendingBuffer = true;
        clearBufferTimer();
        const remainingBuffered = pendingBufferRef.current.turns.filter(
          (t) => t.turnKey !== utteranceId,
        );
        if (remainingBuffered.length === 0) {
          pendingBufferRef.current = null;
        } else {
          const assembledRemainingText = assembleContinuationTexts(
            remainingBuffered.map((t) => t.text),
          );
          if (!isUtteranceIncompleteForEvaluation(assembledRemainingText)) {
            pendingBufferRef.current = null;
            evaluateAssembledTurns(remainingBuffered);
          } else {
            const nowMs = Date.now();
            const updatedBuffer: ContinuationBuffer = {
              turns: remainingBuffered,
              startedAtMs: pendingBufferRef.current.startedAtMs,
              lastUpdatedAtMs: nowMs,
            };
            const waitMs = computeContinuationWaitMs(updatedBuffer, nowMs, {
              hasActivePartial: partialTranscriptRef.current.trim().length > 0,
            });
            scheduleBufferFlush(updatedBuffer, waitMs);
          }
        }
      }

      const stagedGuardTarget =
        draftGuardRef.current.getCurrent()?.targetTurn ?? null;
      if (
        outcome.shouldClearStagedDraft ||
        (movedAwayFromEvaluatedRole &&
          targetTurnReferencesUtterance(stagedGuardTarget, utteranceId))
      ) {
        draftGuardRef.current.clear();
        selectedResponseRef.current = null;
        selectedDraftTargetTurnRef.current = null;
        setSelectedResponse(null);
        setSelectedDraftTargetTurn(null);
      }

      const pendingKeySet = new Set(
        (pendingBufferRef.current?.turns ?? []).map((t) => t.turnKey),
      );
      const nonBufferedTurns = outcome.allTurns.filter(
        (t) => !pendingKeySet.has(t.turnKey),
      );
      const evalTurns = buildEvaluationTurns(
        nonBufferedTurns,
        assembledGroupsRef.current,
      );

      if (outcome.shouldCancelActiveRequest) {
        requestSeqRef.current += 1;
        activeRequestTurnKeyRef.current = null;
        abortControllerRef.current?.abort();
        statusRef.current = outcome.nextView.status;
        targetTurnRef.current = outcome.nextView.targetTurn;
        suggestionsTurnRef.current = outcome.nextView.suggestionsTurn;
        suggestionsRef.current = outcome.nextView.suggestions;
        opportunityReasonRef.current = outcome.nextView.opportunityReason;
        errorRef.current = outcome.nextView.error;
        uncertaintyLevelRef.current = null;
        uncertaintyReasonRef.current = null;
        requiresClarificationRef.current = false;
        clarificationPromptRef.current = null;
        setStatus(outcome.nextView.status);
        setTargetTurn(outcome.nextView.targetTurn);
        setSuggestionsTurn(outcome.nextView.suggestionsTurn);
        setSuggestions(outcome.nextView.suggestions);
        setOpportunityReason(outcome.nextView.opportunityReason);
        setError(outcome.nextView.error);
        setUncertaintyLevel(null);
        setUncertaintyReason(null);
        setRequiresClarification(false);
        setClarificationPrompt(null);

        if (brokenGroups.length > 0 && evalTurns.length > 0) {
          const brokenDecision = reassessAfterRoleChange(
            evalTurns,
            utteranceId,
            activeMode,
          );
          if (brokenDecision.action === "evaluate") {
            const groupTurns = [brokenDecision.targetTurn];
            const targetMeta = buildTargetTurnFromGroup(
              groupTurns,
              utterancesRef.current,
            );
            const historyForRequest = buildHistoryForSuggestionRequest(
              evalTurns,
              summarizedTurnSignaturesRef.current,
              { hasContextSummary: Boolean(outcome.nextContextSummary) },
            );
            void requestSuggestions(
              historyForRequest,
              brokenDecision.targetTurn,
              false,
              targetMeta,
              activeMode,
            );
          }
        }
        return;
      }

      if (removedFromPendingBuffer) {
        return;
      }

      const decision = reassessAfterRoleChange(
        evalTurns,
        utteranceId,
        activeMode,
      );

      if (movedAwayFromEvaluatedRole) {
        const activeTargetKey =
          activeRequestTurnKeyRef.current ??
          suggestionsTurnRef.current?.turnKey ??
          null;
        if (
          decision.action === "no_opportunity" &&
          activeTargetKey === decision.targetTurn.turnKey
        ) {
          requestSeqRef.current += 1;
          activeRequestTurnKeyRef.current = null;
          abortControllerRef.current?.abort();
          const targetObj = createSuggestionTargetTurn(
            decision.targetTurn,
            utterancesRef.current,
          );
          errorRef.current = null;
          targetTurnRef.current = targetObj;
          suggestionsTurnRef.current = null;
          suggestionsRef.current = [];
          opportunityReasonRef.current = decision.reason;
          statusRef.current = "no_opportunity";
          uncertaintyLevelRef.current = null;
          uncertaintyReasonRef.current = null;
          requiresClarificationRef.current = false;
          clarificationPromptRef.current = null;
          setError(null);
          setTargetTurn(targetObj);
          setSuggestionsTurn(null);
          setSuggestions([]);
          setOpportunityReason(decision.reason);
          setStatus("no_opportunity");
          setUncertaintyLevel(null);
          setUncertaintyReason(null);
          setRequiresClarification(false);
          setClarificationPrompt(null);
        }
        return;
      }

      if (decision.action === "evaluate") {
        const alreadyReadyForTarget =
          statusRef.current === "ready" &&
          suggestionsTurnRef.current?.turnKey === decision.targetTurn.turnKey &&
          (suggestionsRef.current.length > 0 || requiresClarificationRef.current);
        const alreadyEvaluatingTarget =
          statusRef.current === "evaluating" &&
          activeRequestTurnKeyRef.current === decision.targetTurn.turnKey;

        if (!alreadyReadyForTarget && !alreadyEvaluatingTarget) {
          const matchingGroup = assembledGroupsRef.current.find(
            (g) => g.targetTurnKey === decision.targetTurn.turnKey,
          );
          const groupTurns = matchingGroup
            ? matchingGroup.contributingTurnKeys
                .map((k) => nonBufferedTurns.find((t) => t.turnKey === k))
                .filter((t): t is ConversationTurn => Boolean(t))
            : [decision.targetTurn];
          const targetMeta = buildTargetTurnFromGroup(
            groupTurns.length > 0 ? groupTurns : [decision.targetTurn],
            utterancesRef.current,
          );
          const historyForRequest = buildHistoryForSuggestionRequest(
            evalTurns,
            summarizedTurnSignaturesRef.current,
            { hasContextSummary: Boolean(outcome.nextContextSummary) },
          );
          void requestSuggestions(
            historyForRequest,
            decision.targetTurn,
            false,
            targetMeta,
            activeMode,
          );
        }
      } else if (decision.action === "no_opportunity") {
        requestSeqRef.current += 1;
        activeRequestTurnKeyRef.current = null;
        abortControllerRef.current?.abort();
        const targetObj = createSuggestionTargetTurn(
          decision.targetTurn,
          utterancesRef.current,
        );
        errorRef.current = null;
        targetTurnRef.current = targetObj;
        suggestionsTurnRef.current = null;
        suggestionsRef.current = [];
        opportunityReasonRef.current = decision.reason;
        statusRef.current = "no_opportunity";
        uncertaintyLevelRef.current = null;
        uncertaintyReasonRef.current = null;
        requiresClarificationRef.current = false;
        clarificationPromptRef.current = null;
        setError(null);
        setTargetTurn(targetObj);
        setSuggestionsTurn(null);
        setSuggestions([]);
        setOpportunityReason(decision.reason);
        setStatus("no_opportunity");
        setUncertaintyLevel(null);
        setUncertaintyReason(null);
        setRequiresClarification(false);
        setClarificationPrompt(null);
      }
    },
    [
      clearBufferTimer,
      evaluateAssembledTurns,
      requestSuggestions,
      scheduleBufferFlush,
    ],
  );

  const generateNow = useCallback(() => {
    clearBufferTimer();
    const activeMode = modeRef.current;
    const buffered = pendingBufferRef.current;
    pendingBufferRef.current = null;

    if (buffered && buffered.turns.length > 0) {
      const contributingKeys = buffered.turns.map((t) => t.turnKey);
      const tailTurn = buffered.turns[buffered.turns.length - 1];
      if (buffered.turns.length > 1) {
        const keySet = new Set(contributingKeys);
        assembledGroupsRef.current = [
          ...assembledGroupsRef.current.filter(
            (g) =>
              !g.contributingTurnKeys.some((k) => keySet.has(k)) &&
              !keySet.has(g.targetTurnKey),
          ),
          {
            targetTurnKey: tailTurn.turnKey,
            contributingTurnKeys: contributingKeys,
            role: tailTurn.role,
          },
        ];
        for (const key of contributingKeys) {
          summarizedTurnSignaturesRef.current.delete(key);
        }
      }
      const targetRole: ConversationRole =
        activeMode === "reconstruct" ? "user" : "speaker";
      if (tailTurn.role === targetRole && !tailTurn.turnKey.startsWith("user:")) {
        recentUnitRef.current = {
          turns: buffered.turns,
          arrivedAtMs: Date.now(),
        };
      }
    }

    const evaluationTurns = buildEvaluationTurns(
      allFinalTurnsRef.current,
      assembledGroupsRef.current,
    );
    const targetRole: ConversationRole =
      activeMode === "reconstruct" ? "user" : "speaker";
    const latestTargetTurn = [...evaluationTurns]
      .reverse()
      .find((t) => t.role === targetRole && !t.turnKey.startsWith("user:"));

    if (!latestTargetTurn) {
      return;
    }

    const matchingGroup = assembledGroupsRef.current.find(
      (g) => g.targetTurnKey === latestTargetTurn.turnKey,
    );
    const groupTurns = matchingGroup
      ? matchingGroup.contributingTurnKeys
          .map((k) => allFinalTurnsRef.current.find((t) => t.turnKey === k))
          .filter((t): t is ConversationTurn => Boolean(t))
      : [latestTargetTurn];
    const targetMeta = buildTargetTurnFromGroup(
      groupTurns.length > 0 ? groupTurns : [latestTargetTurn],
      utterancesRef.current,
    );

    const targetIndex = evaluationTurns.findIndex(
      (t) => t.turnKey === latestTargetTurn.turnKey,
    );
    const effectiveTurns =
      targetIndex !== -1
        ? evaluationTurns.slice(0, targetIndex + 1)
        : evaluationTurns;

    const historyForRequest = buildHistoryForSuggestionRequest(
      effectiveTurns,
      summarizedTurnSignaturesRef.current,
      { hasContextSummary: Boolean(contextSummaryRef.current) },
    );
    void requestSuggestions(
      historyForRequest,
      latestTargetTurn,
      true,
      targetMeta,
      activeMode,
    );
  }, [clearBufferTimer, requestSuggestions]);

  const setMode = useCallback(
    (nextMode: SuggestionMode) => {
      if (nextMode === modeRef.current) return;
      flushPendingBuffer();
      recentUnitRef.current = null;
      modeRef.current = nextMode;
      setModeState(nextMode);
    },
    [flushPendingBuffer],
  );

  const clearSelectedResponse = useCallback(() => {
    draftGuardRef.current.clear();
    setSelectedResponse(null);
    setSelectedDraftTargetTurn(null);
  }, []);

  const dismissConfirmedNotice = useCallback(() => {
    setLastConfirmedResponse(null);
  }, []);

  const dismissError = useCallback(() => {
    errorRef.current = null;
    setError(null);
    if (statusRef.current === "error") {
      const nextStatus: SuggestionStatus =
        suggestionsRef.current.length > 0 || requiresClarificationRef.current
          ? "ready"
          : "idle";
      statusRef.current = nextStatus;
      setStatus(nextStatus);
    }
  }, []);

  const cancelUnconfirmedReconstruction = useCallback(
    (discardUtteranceIds?: readonly string[]) => {
      clearBufferTimer();
      pendingBufferRef.current = null;
      recentUnitRef.current = null;
      requestSeqRef.current += 1;
      activeRequestTurnKeyRef.current = null;
      activeRequestSignatureRef.current = null;
      abortControllerRef.current?.abort();
      abortControllerRef.current = null;
      draftGuardRef.current.clear();

      if (discardUtteranceIds && discardUtteranceIds.length > 0) {
        const validDiscardKeys = discardUtteranceIds.filter(
          (key) => key && !key.startsWith("user:"),
        );
        if (validDiscardKeys.length > 0) {
          const discardSet = new Set(validDiscardKeys);
          const nextReplacedKeys = new Set(replacedUtteranceKeysRef.current);
          for (const key of validDiscardKeys) {
            nextReplacedKeys.add(key);
            summarizedTurnSignaturesRef.current.delete(key);
          }
          replacedUtteranceKeysRef.current = nextReplacedKeys;

          const discardGroupKey = `cancelled:${Date.now()}:${validDiscardKeys[0]}`;
          const nextReplacements: ReconstructedTurnReplacements = {
            ...reconstructedTurnReplacementsRef.current,
            [discardGroupKey]: validDiscardKeys,
          };
          reconstructedTurnReplacementsRef.current = nextReplacements;
          setReconstructedTurnReplacements(nextReplacements);

          assembledGroupsRef.current = assembledGroupsRef.current.filter(
            (g) =>
              !discardSet.has(g.targetTurnKey) &&
              !g.contributingTurnKeys.some((k) => discardSet.has(k)),
          );
        }
      }

      statusRef.current = "idle";
      targetTurnRef.current = null;
      suggestionsTurnRef.current = null;
      suggestionsRef.current = [];
      opportunityReasonRef.current = null;
      errorRef.current = null;
      selectedResponseRef.current = null;
      selectedDraftTargetTurnRef.current = null;
      uncertaintyLevelRef.current = null;
      uncertaintyReasonRef.current = null;
      requiresClarificationRef.current = false;
      clarificationPromptRef.current = null;

      setTargetTurn(null);
      setSuggestionsTurn(null);
      setSuggestions([]);
      setOpportunityReason(null);
      setSelectedResponse(null);
      setSelectedDraftTargetTurn(null);
      setError(null);
      setUncertaintyLevel(null);
      setUncertaintyReason(null);
      setRequiresClarification(false);
      setClarificationPrompt(null);
      setStatus("idle");
    },
    [clearBufferTimer],
  );

  const resetSuggestions = useCallback(() => {
    clearBufferTimer();
    pendingBufferRef.current = null;
    assembledGroupsRef.current = [];
    recentUnitRef.current = null;
    requestSeqRef.current += 1;
    activeRequestTurnKeyRef.current = null;
    activeRequestSignatureRef.current = null;
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
    processedSignaturesRef.current.clear();
    summarizedTurnSignaturesRef.current.clear();
    draftGuardRef.current.reset();
    contextSummaryRef.current = null;
    roleOverridesRef.current = {};
    utteranceModesRef.current = {};
    reconstructedTurnReplacementsRef.current = {};
    replacedUtteranceKeysRef.current = new Set();
    statusRef.current = "idle";
    targetTurnRef.current = null;
    suggestionsTurnRef.current = null;
    suggestionsRef.current = [];
    opportunityReasonRef.current = null;
    errorRef.current = null;
    selectedResponseRef.current = null;
    selectedDraftTargetTurnRef.current = null;
    uncertaintyLevelRef.current = null;
    uncertaintyReasonRef.current = null;
    requiresClarificationRef.current = false;
    clarificationPromptRef.current = null;
    setUserTurns([]);
    setRoleOverrides({});
    setUtteranceModes({});
    setReconstructedTurnReplacements({});
    setTargetTurn(null);
    setSuggestionsTurn(null);
    setSuggestions([]);
    setContextSummary(null);
    setOpportunityReason(null);
    setSelectedResponse(null);
    setSelectedDraftTargetTurn(null);
    setLastConfirmedResponse(null);
    setStabilizedEarlySignal("none");
    setError(null);
    setUncertaintyLevel(null);
    setUncertaintyReason(null);
    setRequiresClarification(false);
    setClarificationPrompt(null);
    setStatus("idle");
  }, [clearBufferTimer]);

  useEffect(() => {
    return () => {
      clearBufferTimer();
      abortControllerRef.current?.abort();
    };
  }, [clearBufferTimer]);

  const getTargetTurnAudio = useCallback(
    (targetTurnOverride?: SuggestionTargetTurn | null): ContinuationAudioResult => {
      const resolvedTarget =
        targetTurnOverride !== undefined
          ? targetTurnOverride
          : targetTurnRef.current;
      return retrieveTurnAudioForMode({
        mode: modeRef.current,
        targetTurn: resolvedTarget,
        getContinuationGroupAudio: getContinuationGroupAudioRef.current,
      });
    },
    [],
  );

  const hasPartnerSpeech = allFinalTurns.some((turn) =>
    mode === "reconstruct"
      ? turn.role === "user" &&
        !turn.turnKey.startsWith("user:") &&
        turn.text.trim().length > 0
      : turn.role === "speaker" && turn.text.trim().length > 0,
  );

  return {
    mode,
    setMode,
    utteranceModes,
    replacedUtteranceKeys,
    liveContext,
    confirmedMessages: userTurns,
    confirmedRepliesCount: userTurns.length,
    roleOverrides,
    hasPartnerSpeech,
    status,
    targetTurn,
    suggestionsTurn,
    contextSummary,
    opportunityReason,
    suggestions,
    uncertaintyLevel,
    uncertaintyReason,
    requiresClarification,
    clarificationPrompt,
    selectedResponse,
    selectedDraftTargetTurn,
    lastConfirmedResponse,
    error,
    selectSuggestion,
    saveEditedSuggestion,
    confirmSelectedResponse,
    rejectSuggestion,
    toggleUtteranceRole,
    generateNow,
    flushPendingBuffer,
    cancelUnconfirmedReconstruction,
    getTargetTurnAudio,
    clearSelectedResponse,
    dismissConfirmedNotice,
    dismissError,
    resetSuggestions,
  };
}
