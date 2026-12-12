import { useEffect, useState } from "react";
import {
  AlertCircle,
  Check,
  CheckCircle2,
  Copy,
  HelpCircle,
  Pencil,
  RefreshCw,
  X,
} from "lucide-react";
import type {
  ConversationContextSummary,
  LiveConversationContext,
  ReconstructionUncertaintyLevel,
  SuggestedResponse,
  SuggestionError,
  SuggestionMode,
  SuggestionStatus,
  SuggestionTargetTurn,
} from "../types/suggestions";

interface SuggestionPanelProps {
  mode?: SuggestionMode;
  liveContext: LiveConversationContext;
  confirmedRepliesCount: number;
  status: SuggestionStatus;
  targetTurn?: SuggestionTargetTurn | null;
  suggestionsTurn?: SuggestionTargetTurn | null;
  contextSummary: ConversationContextSummary | null;
  opportunityReason: string | null;
  suggestions: SuggestedResponse[];
  uncertaintyLevel?: ReconstructionUncertaintyLevel | null;
  uncertaintyReason?: string | null;
  requiresClarification?: boolean;
  clarificationPrompt?: string | null;
  selectedResponse: string | null;
  selectedDraftTargetTurn?: SuggestionTargetTurn | null;
  lastConfirmedResponse: string | null;
  error: SuggestionError | null;
  hasFinalizedSpeech: boolean;
  isTemporaryReconstruct?: boolean;
  onSelect: (candidate: SuggestedResponse) => void;
  onSaveEdit: (candidateId: string, editedText: string) => void;
  onConfirmSelected: () => void;
  onReject: (candidateId: string) => void;
  onGenerateNow: () => void;
  onClearSelected: () => void;
  onDismissConfirmedNotice: () => void;
  onDismissError: () => void;
  onCancelTemporaryReconstruction?: () => void;
}

function formatEarlySignal(
  signal: LiveConversationContext["earlySignal"],
  mode: SuggestionMode,
): string | null {
  if (mode === "reconstruct") {
    switch (signal) {
      case "developing_question":
      case "developing_request":
      case "developing_statement":
        return "Live partial: capturing user speech";
      default:
        return null;
    }
  }
  switch (signal) {
    case "developing_question":
      return "Live partial: question forming";
    case "developing_request":
      return "Live partial: prompt forming";
    case "developing_statement":
      return "Live partial: speaker continuing";
    default:
      return null;
  }
}

function formatTurnLabel(turn: SuggestionTargetTurn): string {
  let num = "Turn";
  if (
    turn.startTurnNumber !== undefined &&
    turn.turnNumber !== undefined &&
    turn.startTurnNumber < turn.turnNumber
  ) {
    num = `Turn ${String(turn.startTurnNumber).padStart(2, "0")}–${String(turn.turnNumber).padStart(2, "0")}`;
  } else if (turn.turnNumber !== undefined) {
    num = `Turn ${String(turn.turnNumber).padStart(2, "0")}`;
  }
  return `${num} · ${turn.timestamp}`;
}

function formatTurnSnippet(text: string, maxLen = 110): string {
  const cleaned = text.trim().replace(/\s+/g, " ");
  if (cleaned.length <= maxLen) return cleaned;
  return `${cleaned.slice(0, maxLen - 1).trimEnd()}…`;
}

export function SuggestionPanel({
  mode = "reply",
  liveContext,
  confirmedRepliesCount,
  status,
  targetTurn = null,
  suggestionsTurn = null,
  contextSummary,
  opportunityReason,
  suggestions,
  uncertaintyLevel = null,
  uncertaintyReason = null,
  requiresClarification = false,
  clarificationPrompt = null,
  selectedResponse,
  selectedDraftTargetTurn = null,
  lastConfirmedResponse,
  error,
  hasFinalizedSpeech,
  isTemporaryReconstruct = false,
  onSelect,
  onSaveEdit,
  onConfirmSelected,
  onReject,
  onGenerateNow,
  onClearSelected,
  onDismissConfirmedNotice,
  onDismissError,
  onCancelTemporaryReconstruction,
}: SuggestionPanelProps) {
  const [editingId, setEditingId] = useState<string | null>(null);
  const [draftText, setDraftText] = useState("");
  const [copied, setCopied] = useState(false);

  const isReconstructMode = mode === "reconstruct";
  const activeSuggestionTargetKey =
    suggestionsTurn?.turnKey ?? targetTurn?.turnKey ?? null;

  useEffect(() => {
    if (
      editingId !== null &&
      (status !== "ready" ||
        !suggestions.some((candidate) => candidate.id === editingId))
    ) {
      setEditingId(null);
      setDraftText("");
    }
  }, [editingId, status, suggestions, activeSuggestionTargetKey]);

  const earlySignalLabel = liveContext.hasActivePartial
    ? formatEarlySignal(liveContext.earlySignal, mode)
    : null;

  const beginEdit = (candidate: SuggestedResponse) => {
    setEditingId(candidate.id);
    setDraftText(candidate.text);
  };

  const cancelEdit = () => {
    setEditingId(null);
    setDraftText("");
  };

  const commitEdit = (candidateId: string) => {
    if (!draftText.trim()) return;
    onSaveEdit(candidateId, draftText);
    setEditingId(null);
    setDraftText("");
  };

  const handleCopySelected = async () => {
    if (!selectedResponse || !navigator.clipboard?.writeText) return;
    try {
      await navigator.clipboard.writeText(selectedResponse);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard write may be unavailable in restricted contexts
    }
  };

  const statusText = isReconstructMode
    ? status === "evaluating"
      ? "Reconstructing message"
      : status === "ready"
        ? requiresClarification && suggestions.length === 0
          ? "Clarification needed"
          : `${suggestions.length} ${suggestions.length === 1 ? "reconstruction" : "interpretations"}`
        : status === "no_opportunity"
          ? "No speech to reconstruct"
          : status === "error"
            ? "Reconstruction error"
            : "Waiting for user speech"
    : status === "evaluating"
      ? "Evaluating context"
      : status === "ready"
        ? `${suggestions.length} ranked ${suggestions.length === 1 ? "option" : "options"}`
        : status === "no_opportunity"
          ? "No reply needed yet"
          : status === "error"
            ? "Suggestion error"
            : "Waiting for conversation";

  const rollingTurnCount = liveContext.turns.length;
  const activeTarget = suggestionsTurn ?? targetTurn;
  const hasReconstructionOutput =
    suggestions.length > 0 || (requiresClarification && Boolean(clarificationPrompt));

  return (
    <section
      aria-labelledby="suggested-responses-heading"
      className="bg-white border border-slate-200 rounded-xl p-6 space-y-5"
    >
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 pb-4 border-b border-slate-200">
        <div>
          <h2
            id="suggested-responses-heading"
            className="text-lg font-semibold text-slate-900 tracking-tight"
          >
            {isReconstructMode
              ? "Message Reconstruction"
              : "Context-Aware Response Suggestions"}
          </h2>
          <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-sm text-slate-600 mt-0.5">
            <span>{statusText}</span>
            {rollingTurnCount > 0 && (
              <>
                <span aria-hidden="true">·</span>
                <span className="font-mono-tabular">
                  {rollingTurnCount}{" "}
                  {rollingTurnCount === 1 ? "turn" : "turns"} in context
                </span>
              </>
            )}
            {confirmedRepliesCount > 0 && (
              <>
                <span aria-hidden="true">·</span>
                <span className="font-mono-tabular">
                  {confirmedRepliesCount} confirmed{" "}
                  {isReconstructMode
                    ? confirmedRepliesCount === 1
                      ? "message"
                      : "messages"
                    : confirmedRepliesCount === 1
                      ? "reply"
                      : "replies"}
                </span>
              </>
            )}
            {contextSummary?.currentTopic && (
              <>
                <span aria-hidden="true">·</span>
                <span>Topic: {contextSummary.currentTopic}</span>
              </>
            )}
            {earlySignalLabel && (
              <>
                <span aria-hidden="true">·</span>
                <span className="text-blue-700 font-medium">
                  {earlySignalLabel}
                </span>
              </>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          {isTemporaryReconstruct && onCancelTemporaryReconstruction && (
            <button
              type="button"
              onClick={onCancelTemporaryReconstruction}
              aria-label="Cancel reconstruction and return to Partner Reply"
              className="inline-flex items-center justify-center gap-1.5 min-h-11 px-4 py-2.5 rounded-lg text-sm font-semibold text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 hover:text-slate-900 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-slate-700 whitespace-nowrap shrink-0 cursor-pointer"
            >
              <X className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span>Cancel</span>
            </button>
          )}

          <button
            type="button"
            onClick={onGenerateNow}
            disabled={!hasFinalizedSpeech || status === "evaluating"}
            className="inline-flex items-center justify-center gap-2 min-h-11 px-4 py-2.5 rounded-lg text-sm font-semibold text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 hover:text-slate-900 disabled:bg-slate-50 disabled:text-slate-400 disabled:border-slate-200 disabled:cursor-not-allowed transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-700 whitespace-nowrap shrink-0 cursor-pointer"
          >
            <RefreshCw
              className={`w-4 h-4 shrink-0 ${status === "evaluating" ? "animate-spin motion-reduce:animate-none" : ""}`}
              aria-hidden="true"
            />
            <span>
              {isReconstructMode ? "Reconstruct Now" : "Suggest Replies Now"}
            </span>
          </button>
        </div>
      </div>

      {contextSummary &&
        (contextSummary.summaryLine ||
          contextSummary.discussionPoints.length > 0) && (
          <div className="text-sm text-slate-600 space-y-2 pb-4 border-b border-slate-100">
            {contextSummary.summaryLine && (
              <p className="text-slate-700 leading-relaxed">
                <span className="text-xs font-semibold text-slate-500 mr-2">
                  Context Summary:
                </span>
                {contextSummary.summaryLine}
              </p>
            )}
            {contextSummary.discussionPoints.length > 0 && (
              <ul className="space-y-1">
                {contextSummary.discussionPoints.map((point, index) => (
                  <li key={index} className="flex items-baseline gap-2">
                    <span className="font-mono-tabular text-xs text-slate-400">
                      {String(index + 1).padStart(2, "0")}.
                    </span>
                    <span className="text-slate-700">{point}</span>
                  </li>
                ))}
              </ul>
            )}
          </div>
        )}

      {/* Layer 3: Confirmed Message Draft Staging */}
      {selectedResponse && (
        <div
          aria-live="polite"
          className="bg-blue-50 border border-blue-200 rounded-lg p-4 sm:p-5 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4"
        >
          <div className="min-w-0">
            <p className="text-xs font-semibold text-blue-900">
              {isReconstructMode
                ? "Confirmed Message Draft (Not yet confirmed)"
                : "Selected Draft (Not yet added to conversation history)"}
            </p>
            {selectedDraftTargetTurn && (
              <p className="text-xs text-blue-800 mt-0.5 truncate">
                {isReconstructMode ? "Reconstructing" : "Replying to"}{" "}
                {formatTurnLabel(selectedDraftTargetTurn)}: “
                {formatTurnSnippet(selectedDraftTargetTurn.text, 90)}”
              </p>
            )}
            <p className="text-lg font-medium text-slate-900 mt-1 break-words">
              {selectedResponse}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={onConfirmSelected}
              className="inline-flex items-center justify-center gap-1.5 min-h-11 px-4 py-2 rounded-lg text-sm font-semibold text-white bg-blue-700 hover:bg-blue-800 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-700 whitespace-nowrap shrink-0 cursor-pointer"
            >
              <CheckCircle2 className="w-4 h-4" aria-hidden="true" />
              <span>
                {isReconstructMode
                  ? "Confirm Intended Message"
                  : "Confirm I Said This"}
              </span>
            </button>
            <button
              type="button"
              onClick={() => void handleCopySelected()}
              className="inline-flex items-center justify-center gap-1.5 min-h-11 px-4 py-2 rounded-lg text-sm font-semibold text-blue-900 bg-white border border-blue-200 hover:bg-blue-100 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-700 whitespace-nowrap shrink-0 cursor-pointer"
            >
              {copied ? (
                <Check className="w-4 h-4 text-emerald-700" aria-hidden="true" />
              ) : (
                <Copy className="w-4 h-4" aria-hidden="true" />
              )}
              <span>{copied ? "Copied" : "Copy"}</span>
            </button>
            <button
              type="button"
              onClick={onClearSelected}
              aria-label="Discard selected draft"
              className="inline-flex items-center justify-center w-11 h-11 rounded-lg text-slate-600 hover:bg-blue-100 hover:text-slate-900 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-700 shrink-0 cursor-pointer"
            >
              <X className="w-4 h-4" aria-hidden="true" />
            </button>
          </div>
        </div>
      )}

      {lastConfirmedResponse && !selectedResponse && (
        <div
          aria-live="polite"
          className="bg-emerald-50 border border-emerald-200 rounded-lg px-4 py-3 flex items-center justify-between gap-4"
        >
          <div className="flex items-center gap-2.5 min-w-0">
            <CheckCircle2
              className="w-4 h-4 text-emerald-700 shrink-0"
              aria-hidden="true"
            />
            <p className="text-sm text-emerald-950 truncate">
              {isReconstructMode
                ? "Confirmed message added to conversation history:"
                : "Added confirmed reply to conversation history:"}{" "}
              <span className="font-medium">“{lastConfirmedResponse}”</span>
            </p>
          </div>
          <button
            type="button"
            onClick={onDismissConfirmedNotice}
            aria-label="Dismiss confirmation notice"
            className="inline-flex items-center justify-center w-9 h-9 rounded-lg text-emerald-800 hover:bg-emerald-100 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-emerald-700 shrink-0 cursor-pointer"
          >
            <X className="w-4 h-4" aria-hidden="true" />
          </button>
        </div>
      )}

      {error && (
        <div
          role="alert"
          className="bg-red-50 border border-red-200 rounded-lg p-4 flex items-start justify-between gap-4"
        >
          <div className="flex items-start gap-2.5 min-w-0">
            <AlertCircle
              className="w-5 h-5 text-red-700 shrink-0 mt-0.5"
              aria-hidden="true"
            />
            <div className="min-w-0">
              <p className="text-sm font-semibold text-red-900">
                {isReconstructMode
                  ? "Reconstruction engine unavailable"
                  : "Suggestion engine unavailable"}
              </p>
              <p className="text-sm text-red-800 mt-0.5 leading-relaxed">
                {error.message}
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onDismissError}
            aria-label="Dismiss suggestion error"
            className="inline-flex items-center justify-center w-10 h-10 rounded-lg text-red-700 hover:bg-red-100 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-red-700 shrink-0 cursor-pointer"
          >
            <X className="w-4 h-4" aria-hidden="true" />
          </button>
        </div>
      )}

      {status === "evaluating" ? (
        <div className="space-y-3" aria-busy="true">
          {targetTurn && (
            <div className="bg-slate-50 border border-slate-200 rounded-lg px-4 py-3">
              <p className="text-xs font-semibold text-slate-600">
                {isReconstructMode ? "Recognized speech (verbatim ASR)" : "Evaluating"}{" "}
                <span className="font-mono-tabular text-slate-700 ml-1">
                  {formatTurnLabel(targetTurn)}
                </span>
              </p>
              <p className="text-base text-slate-900 mt-1">
                “{formatTurnSnippet(targetTurn.text, 160)}”
              </p>
            </div>
          )}
          <div className="divide-y divide-slate-200">
            {(isReconstructMode ? [1, 2] : [1, 2, 3]).map((row) => (
              <div key={row} className="py-4 first:pt-2 last:pb-0 space-y-2.5">
                <div className="h-3.5 w-36 bg-slate-200 rounded animate-pulse motion-reduce:animate-none" />
                <div className="h-5 w-4/5 bg-slate-100 rounded animate-pulse motion-reduce:animate-none" />
              </div>
            ))}
          </div>
        </div>
      ) : hasReconstructionOutput ? (
        <div className="space-y-4">
          {/* Layer 1: Recognized speech */}
          {activeTarget && (
            <div
              className={
                isReconstructMode
                  ? "bg-slate-50 border border-slate-200 rounded-lg px-4 py-3"
                  : ""
              }
            >
              {isReconstructMode ? (
                <>
                  <div className="flex items-center justify-between gap-2 text-xs text-slate-600">
                    <span className="font-semibold text-slate-700">
                      Recognized speech (verbatim ASR)
                    </span>
                    <span className="font-mono-tabular">
                      {formatTurnLabel(activeTarget)}
                    </span>
                  </div>
                  <p className="text-base text-slate-900 mt-1 break-words">
                    “{formatTurnSnippet(activeTarget.text, 180)}”
                  </p>
                </>
              ) : (
                <p className="text-xs font-medium text-slate-600">
                  Suggestions for{" "}
                  <span className="font-mono-tabular text-slate-800">
                    {formatTurnLabel(activeTarget)}
                  </span>
                  : “{formatTurnSnippet(activeTarget.text)}”
                </p>
              )}
            </div>
          )}

          {/* Layer 2: Possible intended message / Uncertainty & Clarification */}
          {isReconstructMode &&
            (uncertaintyLevel === "uncertain" || requiresClarification) && (
              <div
                aria-live="polite"
                className="bg-amber-50 border border-amber-200 rounded-lg px-4 py-3 flex items-start gap-3"
              >
                <HelpCircle
                  className="w-5 h-5 text-amber-700 shrink-0 mt-0.5"
                  aria-hidden="true"
                />
                <div className="min-w-0 space-y-1">
                  <p className="text-xs font-semibold text-amber-900">
                    {requiresClarification
                      ? "Needs clarification — please confirm or repeat before using"
                      : "Uncertain recognition — review interpretations carefully"}
                  </p>
                  {uncertaintyReason && (
                    <p className="text-sm text-amber-900 leading-relaxed">
                      {uncertaintyReason}
                    </p>
                  )}
                  {requiresClarification && clarificationPrompt && (
                    <p className="text-base font-medium text-slate-900 pt-0.5">
                      {clarificationPrompt}
                    </p>
                  )}
                  {requiresClarification && suggestions.length === 0 && (
                    <div className="pt-2">
                      <button
                        type="button"
                        onClick={onGenerateNow}
                        disabled={!hasFinalizedSpeech}
                        className="inline-flex items-center justify-center gap-1.5 min-h-10 px-3.5 py-2 rounded-lg text-xs font-semibold text-amber-950 bg-white border border-amber-300 hover:bg-amber-100 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-700 cursor-pointer"
                      >
                        <RefreshCw className="w-3.5 h-3.5" aria-hidden="true" />
                        <span>Try Reconstruction Again</span>
                      </button>
                    </div>
                  )}
                </div>
              </div>
            )}

          {suggestions.length > 0 && (
            <div className="space-y-2">
              {isReconstructMode && (
                <p className="text-xs font-semibold text-slate-600">
                  Possible intended message
                </p>
              )}
              <ol className="divide-y divide-slate-200">
                {suggestions.map((candidate) => {
                  const isEditing = editingId === candidate.id;
                  const labelText = isReconstructMode
                    ? candidate.candidateKind === "alternative"
                      ? "Alternative interpretation"
                      : "Suggested reconstruction"
                    : `Option ${String(candidate.rank).padStart(2, "0")}`;

                  return (
                    <li key={candidate.id} className="py-4 first:pt-1 last:pb-1">
                      <div className="flex items-center gap-2 text-xs text-slate-500 mb-2">
                        <span
                          className={`font-semibold ${
                            isReconstructMode &&
                            candidate.candidateKind !== "alternative"
                              ? "text-blue-800"
                              : "text-slate-700"
                          } ${!isReconstructMode ? "font-mono-tabular" : ""}`}
                        >
                          {labelText}
                        </span>
                        {!isReconstructMode && candidate.intentLabel && (
                          <>
                            <span aria-hidden="true">·</span>
                            <span>{candidate.intentLabel}</span>
                          </>
                        )}
                      </div>

                      {isEditing ? (
                        <div className="space-y-3">
                          <label
                            htmlFor={`edit-suggestion-${candidate.id}`}
                            className="sr-only"
                          >
                            {isReconstructMode
                              ? "Edit reconstructed message"
                              : "Edit suggested response"}
                          </label>
                          <textarea
                            id={`edit-suggestion-${candidate.id}`}
                            value={draftText}
                            onChange={(e) => setDraftText(e.target.value)}
                            rows={2}
                            className="w-full rounded-lg border border-slate-300 px-3.5 py-2.5 text-base text-slate-900 focus:outline-2 focus:outline-blue-700"
                          />
                          <div className="flex flex-wrap items-center gap-2.5">
                            <button
                              type="button"
                              onClick={() => commitEdit(candidate.id)}
                              disabled={!draftText.trim()}
                              className="inline-flex items-center justify-center gap-1.5 min-h-11 px-4 py-2 rounded-lg text-sm font-semibold text-white bg-blue-700 hover:bg-blue-800 disabled:bg-slate-200 disabled:text-slate-500 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-700 whitespace-nowrap shrink-0 cursor-pointer"
                            >
                              <Check className="w-4 h-4" aria-hidden="true" />
                              <span>Stage Edited Draft</span>
                            </button>
                            <button
                              type="button"
                              onClick={cancelEdit}
                              className="inline-flex items-center justify-center min-h-11 px-4 py-2 rounded-lg text-sm font-semibold text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-slate-700 whitespace-nowrap shrink-0 cursor-pointer"
                            >
                              Cancel
                            </button>
                          </div>
                        </div>
                      ) : (
                        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
                          <p className="text-lg leading-relaxed text-slate-900 break-words">
                            {candidate.text}
                          </p>

                          <div className="flex flex-wrap items-center gap-2 shrink-0">
                            <button
                              type="button"
                              onClick={() => onSelect(candidate)}
                              className="inline-flex items-center justify-center gap-1.5 min-h-11 px-4 py-2 rounded-lg text-sm font-semibold text-white bg-blue-700 hover:bg-blue-800 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-700 whitespace-nowrap shrink-0 cursor-pointer"
                            >
                              <Check className="w-4 h-4" aria-hidden="true" />
                              <span>Select</span>
                            </button>

                            <button
                              type="button"
                              onClick={() => beginEdit(candidate)}
                              className="inline-flex items-center justify-center gap-1.5 min-h-11 px-4 py-2 rounded-lg text-sm font-semibold text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 hover:text-slate-900 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-slate-700 whitespace-nowrap shrink-0 cursor-pointer"
                            >
                              <Pencil className="w-4 h-4" aria-hidden="true" />
                              <span>Edit</span>
                            </button>

                            <button
                              type="button"
                              onClick={() => onReject(candidate.id)}
                              aria-label={`Reject option ${candidate.rank}`}
                              className="inline-flex items-center justify-center gap-1.5 min-h-11 px-3.5 py-2 rounded-lg text-sm font-medium text-slate-600 hover:text-red-700 hover:bg-red-50 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-red-700 whitespace-nowrap shrink-0 cursor-pointer"
                            >
                              <X className="w-4 h-4" aria-hidden="true" />
                              <span>Reject</span>
                            </button>
                          </div>
                        </div>
                      )}
                    </li>
                  );
                })}
              </ol>
            </div>
          )}
        </div>
      ) : (
        <div className="py-4 space-y-1.5">
          {status === "no_opportunity" && targetTurn && (
            <p className="text-xs font-medium text-slate-500">
              {isReconstructMode ? "Recognized speech" : "Evaluated"}{" "}
              <span className="font-mono-tabular text-slate-700">
                {formatTurnLabel(targetTurn)}
              </span>
              : “{formatTurnSnippet(targetTurn.text)}”
            </p>
          )}
          <p className="text-base text-slate-600 leading-relaxed">
            {status === "no_opportunity"
              ? opportunityReason ||
                (isReconstructMode
                  ? "No intended message reconstruction was produced for the latest utterance."
                  : "No response opportunity detected for the latest turn. Suggestions appear automatically when the speaker asks a question, makes a proposal, or invites a reply.")
              : isReconstructMode
                ? "Start listening to speak. Finalized speech recognition turns will be reconstructed here so you can review, edit, and confirm your intended message."
                : "Start listening to capture spoken English. Once a finalized turn creates a response opportunity, three diverse sentence options will appear here for you to select, edit, confirm, or reject."}
          </p>
        </div>
      )}
    </section>
  );
}
