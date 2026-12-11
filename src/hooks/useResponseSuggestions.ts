import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { FinalizedUtterance } from "../types/transcription";
import type {
  ConversationContextSummary,
  ConversationTurn,
  SuggestedResponse,
  SuggestionApiResponse,
  SuggestionError,
  SuggestionStatus,
} from "../types/suggestions";
import {
  assessResponseOpportunity,
  buildAllFinalTurns,
  buildHistoryForSuggestionRequest,
  buildLiveConversationContext,
  classifyPartialSignal,
  syncContextSummaryWithTurn,
} from "../utils/transcriptProcessing";
import type { EarlyOpportunitySignal } from "../types/suggestions";

export const EARLY_ASSESSMENT_DEBOUNCE_MS = 450;

interface UseResponseSuggestionsParams {
  utterances: FinalizedUtterance[];
  partialTranscript: string;
}

export interface StagedDraft {
  candidateId: string | null;
  text: string;
}

export type ParsedSuggestionHttpResult =
  | {
      kind: "ready";
      context: ConversationContextSummary | null;
      reason: string | null;
      suggestions: SuggestedResponse[];
    }
  | {
      kind: "no_opportunity";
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

  // Browser `fetch(..., { redirect: "manual" })` exposes cross-origin/auth 302s
  // as an opaque redirect (`type === "opaqueredirect"`, `status === 0`, empty body).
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

  if (!shouldSuggest) {
    return {
      kind: "no_opportunity",
      context,
      reason,
      suggestions: [],
    };
  }

  const nextSuggestions = Array.isArray(parsed.suggestions)
    ? parsed.suggestions
    : [];

  if (nextSuggestions.length === 3) {
    return {
      kind: "ready",
      context,
      reason,
      suggestions: nextSuggestions,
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
 * rejecting a candidate immediately clears any matching staged draft.
 */
export function createDraftGuard() {
  let staged: StagedDraft | null = null;
  let userTurnSeq = 0;

  return {
    getCurrent(): StagedDraft | null {
      return staged;
    },
    stage(candidateId: string | null, text: string): StagedDraft | null {
      const cleaned = text.trim();
      if (!cleaned) return staged;
      staged = { candidateId, text: cleaned };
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
      anchorKey: string,
      timestamp: string,
    ): ConversationTurn | null {
      if (!staged) return null;
      const text = staged.text.trim();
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
}: UseResponseSuggestionsParams) {
  const [userTurns, setUserTurns] = useState<ConversationTurn[]>([]);
  const [status, setStatus] = useState<SuggestionStatus>("idle");
  const [contextSummary, setContextSummary] =
    useState<ConversationContextSummary | null>(null);
  const [opportunityReason, setOpportunityReason] = useState<string | null>(
    null,
  );
  const [suggestions, setSuggestions] = useState<SuggestedResponse[]>([]);
  const [selectedResponse, setSelectedResponse] = useState<string | null>(null);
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

  const partialTranscriptRef = useRef(partialTranscript);
  partialTranscriptRef.current = partialTranscript;
  const suggestionsRef = useRef(suggestions);
  suggestionsRef.current = suggestions;
  const contextSummaryRef = useRef(contextSummary);
  contextSummaryRef.current = contextSummary;

  const allFinalTurns = useMemo(
    () => buildAllFinalTurns(utterances, userTurns),
    [utterances, userTurns],
  );
  const allFinalTurnsRef = useRef(allFinalTurns);
  allFinalTurnsRef.current = allFinalTurns;

  // Merges finalized speaker turns, explicitly confirmed user turns, and at most
  // one active developing partial turn immediately for live transcript context.
  const immediateLiveContext = useMemo(
    () => buildLiveConversationContext(utterances, userTurns, partialTranscript),
    [utterances, userTurns, partialTranscript],
  );

  // Debounce only the early-opportunity assessment on developing partials so
  // rapid token updates settle cleanly without flickering or calling Gemini.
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
    ) => {
      abortControllerRef.current?.abort();
      const controller = new AbortController();
      abortControllerRef.current = controller;
      const mySeq = ++requestSeqRef.current;

      setStatus("evaluating");
      setError(null);

      try {
        const response = await fetch("/api/suggestions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          cache: "no-store",
          redirect: "manual",
          signal: controller.signal,
          body: JSON.stringify({
            history,
            latestFinalUtterance,
            activePartialText: partialTranscriptRef.current.trim() || undefined,
            previousContextSummary: contextSummaryRef.current,
            forceSuggest,
          }),
        });

        const contentType = response.headers.get("content-type");
        const rawText =
          response.type === "opaqueredirect" ? "" : await response.text();
        if (controller.signal.aborted || requestSeqRef.current !== mySeq) {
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
          setError(parsedResult.error);
          setSuggestions([]);
          setStatus("error");
          return;
        }

        // Record every turn included in this request as summarized, then replay any
        // turns confirmed or finalized while the request was in flight onto parsed.context.
        for (const sentTurn of history) {
          summarizedTurnSignaturesRef.current.set(sentTurn.turnKey, sentTurn.text);
        }
        summarizedTurnSignaturesRef.current.set(
          latestFinalUtterance.turnKey,
          latestFinalUtterance.text,
        );

        let nextSummary: ConversationContextSummary | null =
          parsedResult.context ?? contextSummaryRef.current;
        for (const turn of allFinalTurnsRef.current) {
          if (summarizedTurnSignaturesRef.current.get(turn.turnKey) !== turn.text) {
            nextSummary = syncContextSummaryWithTurn(nextSummary, turn);
          }
        }
        if (nextSummary) {
          contextSummaryRef.current = nextSummary;
          setContextSummary(nextSummary);
        }

        setOpportunityReason(parsedResult.reason);

        if (parsedResult.kind === "ready") {
          setSuggestions(parsedResult.suggestions);
          setStatus("ready");
        } else {
          setSuggestions([]);
          setStatus("no_opportunity");
        }
      } catch (err) {
        if (
          (err as { name?: string })?.name === "AbortError" ||
          requestSeqRef.current !== mySeq
        ) {
          return;
        }
        setError({
          code: "NETWORK_ERROR",
          message:
            err instanceof Error
              ? `Network error: ${err.message}`
              : "Could not reach the suggestion service.",
        });
        setSuggestions([]);
        setStatus("error");
      } finally {
        if (abortControllerRef.current === controller) {
          abortControllerRef.current = null;
        }
      }
    },
    [],
  );

  // Finalized utterances are the primary trigger for suggestion generation.
  useEffect(() => {
    if (utterances.length === 0) {
      return;
    }

    const latest = utterances[utterances.length - 1];
    const normalizedText = latest.text.trim();
    if (!normalizedText) {
      return;
    }

    // Prevent duplicate processing of the same finalized utterance id + text.
    const previousSignature = processedSignaturesRef.current.get(latest.id);
    if (previousSignature === normalizedText) {
      return;
    }
    processedSignaturesRef.current.set(latest.id, normalizedText);

    const latestFinalTurn: ConversationTurn = {
      turnKey: latest.id,
      role: "speaker",
      text: normalizedText,
      timestamp: latest.timestamp,
      isFinal: true,
    };

    const priorTurns = allFinalTurnsRef.current.filter(
      (turn) => turn.turnKey !== latest.id,
    );

    const assessment = assessResponseOpportunity(latestFinalTurn, priorTurns);

    if (!assessment.shouldEvaluate) {
      abortControllerRef.current?.abort();
      setError(null);
      setSuggestions([]);
      setOpportunityReason(assessment.reason);
      setStatus("no_opportunity");

      // Synchronize compact context summary locally with non-filler skipped turns
      // without issuing an extra Gemini request.
      const synced = syncContextSummaryWithTurn(
        contextSummaryRef.current,
        latestFinalTurn,
      );
      if (synced !== contextSummaryRef.current) {
        contextSummaryRef.current = synced;
        setContextSummary(synced);
      }
      return;
    }

    const historyForRequest = buildHistoryForSuggestionRequest(
      allFinalTurnsRef.current,
      summarizedTurnSignaturesRef.current,
      { hasContextSummary: Boolean(contextSummaryRef.current) },
    );
    void requestSuggestions(historyForRequest, latestFinalTurn, false);
  }, [utterances, requestSuggestions]);

  // Selecting only stages the candidate for review/copy/editing; it NEVER records
  // the response into conversation history.
  const selectSuggestion = useCallback((candidate: SuggestedResponse) => {
    const staged = draftGuardRef.current.stage(candidate.id, candidate.text);
    if (!staged) return;
    setSelectedResponse(staged.text);
    setLastConfirmedResponse(null);
  }, []);

  // Editing updates the staged selection (and candidate row text) without adding
  // to conversation history until explicitly confirmed.
  const saveEditedSuggestion = useCallback(
    (candidateId: string, editedText: string) => {
      const staged = draftGuardRef.current.stage(candidateId, editedText);
      if (!staged) return;

      setSuggestions((prev) =>
        prev.map((item) =>
          item.id === candidateId ? { ...item, text: staged.text } : item,
        ),
      );
      setSelectedResponse(staged.text);
      setLastConfirmedResponse(null);
    },
    [],
  );

  // Explicit confirmation is the ONLY path that adds a user reply to rolling
  // conversation history. Synchronous draftGuardRef prevents double-confirmations.
  const confirmSelectedResponse = useCallback(() => {
    const lastSpeakerTurn = [...utterances]
      .reverse()
      .find((u) => u.text.trim().length > 0);
    const anchorKey = lastSpeakerTurn?.id ?? "start";

    const confirmedTurn = draftGuardRef.current.consumeForConfirmation(
      anchorKey,
      formatClockTime(new Date()),
    );
    if (!confirmedTurn) return;

    setUserTurns((prev) => [...prev, confirmedTurn]);
    setLastConfirmedResponse(confirmedTurn.text);
    setSelectedResponse(null);

    const synced = syncContextSummaryWithTurn(
      contextSummaryRef.current,
      confirmedTurn,
    );
    if (synced !== contextSummaryRef.current) {
      contextSummaryRef.current = synced;
      setContextSummary(synced);
    }
  }, [utterances]);

  const rejectSuggestion = useCallback((candidateId: string) => {
    if (draftGuardRef.current.clearIfRejected(candidateId)) {
      setSelectedResponse(null);
    }

    const remaining = suggestionsRef.current.filter(
      (item) => item.id !== candidateId,
    );
    setSuggestions(remaining);
    if (remaining.length === 0) {
      setStatus("no_opportunity");
      setOpportunityReason(
        "All suggested options were dismissed. Click Suggest Replies Now to generate fresh options.",
      );
    }
  }, []);

  const generateNow = useCallback(() => {
    const currentFinalTurns = allFinalTurnsRef.current;
    const latestSpeakerTurn = [...currentFinalTurns]
      .reverse()
      .find((t) => t.role === "speaker");

    if (!latestSpeakerTurn) {
      return;
    }

    const historyForRequest = buildHistoryForSuggestionRequest(
      currentFinalTurns,
      summarizedTurnSignaturesRef.current,
      { hasContextSummary: Boolean(contextSummaryRef.current) },
    );
    void requestSuggestions(historyForRequest, latestSpeakerTurn, true);
  }, [requestSuggestions]);

  const clearSelectedResponse = useCallback(() => {
    draftGuardRef.current.clear();
    setSelectedResponse(null);
  }, []);

  const dismissConfirmedNotice = useCallback(() => {
    setLastConfirmedResponse(null);
  }, []);

  const dismissError = useCallback(() => {
    setError(null);
    if (status === "error") {
      setStatus(suggestionsRef.current.length > 0 ? "ready" : "idle");
    }
  }, [status]);

  const resetSuggestions = useCallback(() => {
    requestSeqRef.current += 1;
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
    processedSignaturesRef.current.clear();
    summarizedTurnSignaturesRef.current.clear();
    draftGuardRef.current.reset();
    contextSummaryRef.current = null;
    setUserTurns([]);
    setSuggestions([]);
    setContextSummary(null);
    setOpportunityReason(null);
    setSelectedResponse(null);
    setLastConfirmedResponse(null);
    setStabilizedEarlySignal("none");
    setError(null);
    setStatus("idle");
  }, []);

  useEffect(() => {
    return () => {
      abortControllerRef.current?.abort();
    };
  }, []);

  return {
    liveContext,
    confirmedRepliesCount: userTurns.length,
    status,
    contextSummary,
    opportunityReason,
    suggestions,
    selectedResponse,
    lastConfirmedResponse,
    error,
    selectSuggestion,
    saveEditedSuggestion,
    confirmSelectedResponse,
    rejectSuggestion,
    generateNow,
    clearSelectedResponse,
    dismissConfirmedNotice,
    dismissError,
    resetSuggestions,
  };
}
