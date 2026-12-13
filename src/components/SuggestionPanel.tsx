import { useEffect, useState } from "react";
import {
  AlertCircle,
  Check,
  CheckCircle2,
  Copy,
  HelpCircle,
  Pencil,
  RefreshCw,
  Sparkles,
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
  embedded?: boolean;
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
        return "Capturing your speech";
      default:
        return null;
    }
  }
  switch (signal) {
    case "developing_question":
      return "Question forming";
    case "developing_request":
      return "Prompt forming";
    case "developing_statement":
      return "Speaker continuing";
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
  embedded = false,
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
      ? "Reconstructing your message"
      : status === "ready"
        ? requiresClarification && suggestions.length === 0
          ? "Clarification needed"
          : `${suggestions.length} ${suggestions.length === 1 ? "reconstruction" : "interpretations"}`
        : status === "no_opportunity"
          ? "No speech to reconstruct"
          : status === "error"
            ? "Reconstruction error"
            : "Waiting for your speech"
    : status === "evaluating"
      ? "Evaluating context"
      : status === "ready"
        ? `${suggestions.length} ranked ${suggestions.length === 1 ? "option" : "options"}`
        : status === "no_opportunity"
          ? "No reply needed yet"
          : status === "error"
            ? "Suggestion error"
            : "Waiting for partner speech";

  const rollingTurnCount = liveContext.turns.length;
  const activeTarget = suggestionsTurn ?? targetTurn;
  const hasReconstructionOutput =
    suggestions.length > 0 ||
    (requiresClarification && Boolean(clarificationPrompt));

  return (
    <section
      aria-labelledby="suggested-responses-heading"
      className={
        embedded
          ? "p-5 sm:p-6 space-y-5 transition-colors duration-200"
          : "bg-white dark:bg-[#0C172B] border border-[#DCE4EF] dark:border-[#1E3254] rounded-2xl p-5 sm:p-6 space-y-5 transition-colors duration-200"
      }
    >
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 pb-4 border-b border-[#E6EDF6] dark:border-[#192B4A]">
        <div>
          <h2
            id="suggested-responses-heading"
            className="text-xl font-semibold text-[#0B1B36] dark:text-slate-100 tracking-tight"
          >
            {isReconstructMode
              ? "Message Reconstruction"
              : "Suggested Replies"}
          </h2>
          <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-base text-slate-600 dark:text-slate-400 mt-1">
            <span className="font-medium text-[#0B1B36] dark:text-slate-200">
              {statusText}
            </span>
            {rollingTurnCount > 0 && (
              <>
                <span aria-hidden="true">·</span>
                <span className="font-mono-tabular text-sm">
                  {rollingTurnCount}{" "}
                  {rollingTurnCount === 1 ? "turn" : "turns"} in context
                </span>
              </>
            )}
            {confirmedRepliesCount > 0 && (
              <>
                <span aria-hidden="true">·</span>
                <span className="font-mono-tabular text-sm">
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
                <span className="text-sm">Topic: {contextSummary.currentTopic}</span>
              </>
            )}
            {earlySignalLabel && (
              <>
                <span aria-hidden="true">·</span>
                <span className="text-sm text-cyan-800 dark:text-cyan-300 font-semibold">
                  {earlySignalLabel}
                </span>
              </>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 shrink-0">
          {isTemporaryReconstruct && onCancelTemporaryReconstruction && (
            <button
              type="button"
              onClick={onCancelTemporaryReconstruction}
              aria-label="Cancel reconstruction and return to Partner Reply"
              className="inline-flex items-center justify-center gap-2 min-h-12 px-4 py-2.5 rounded-xl text-base font-semibold text-slate-700 dark:text-slate-200 bg-white dark:bg-[#11213D] border border-slate-300 dark:border-[#243B63] hover:bg-slate-50 dark:hover:bg-[#172C50] hover:text-slate-900 dark:hover:text-white transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-slate-700 whitespace-nowrap shrink-0 cursor-pointer"
            >
              <X className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span>Cancel</span>
            </button>
          )}

          <button
            type="button"
            onClick={onGenerateNow}
            disabled={!hasFinalizedSpeech || status === "evaluating"}
            className="inline-flex items-center justify-center gap-2 min-h-12 px-5 py-2.5 rounded-xl text-base font-semibold text-[#0B1B36] dark:text-slate-100 bg-[#F4F7FB] dark:bg-[#12223D] border border-[#CBD5E1] dark:border-[#243B63] hover:bg-[#EAF0F8] dark:hover:bg-[#192E52] disabled:bg-slate-50 dark:disabled:bg-[#0B1527] disabled:text-slate-400 dark:disabled:text-slate-600 disabled:border-slate-200 dark:disabled:border-[#182844] disabled:cursor-not-allowed transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1D4ED8] whitespace-nowrap shrink-0 cursor-pointer"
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
          <div className="bg-[#F8FAFE] dark:bg-[#091223] rounded-xl px-4 py-3.5 text-base text-slate-700 dark:text-slate-300 space-y-2">
            {contextSummary.summaryLine && (
              <p className="leading-relaxed">
                <span className="font-semibold text-[#0B1B36] dark:text-slate-100 mr-2">
                  Context:
                </span>
                {contextSummary.summaryLine}
              </p>
            )}
            {contextSummary.discussionPoints.length > 0 && (
              <ul className="space-y-1 text-[15px]">
                {contextSummary.discussionPoints.map((point, index) => (
                  <li key={index} className="flex items-baseline gap-2.5">
                    <span className="font-mono-tabular text-xs font-semibold text-slate-500 dark:text-slate-400">
                      {String(index + 1).padStart(2, "0")}.
                    </span>
                    <span className="text-slate-700 dark:text-slate-300">
                      {point}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </div>
        )}

      {/* Selected Draft Staging — Ready for User Confirmation */}
      {selectedResponse && (
        <div
          aria-live="polite"
          className="nt-section-enter bg-[#EFF6FF] dark:bg-[#11254A] border-2 border-[#1D4ED8] dark:border-[#3B82F6] rounded-xl p-5 flex flex-col xl:flex-row xl:items-center xl:justify-between gap-4"
        >
          <div className="min-w-0 space-y-1">
            <p className="text-sm font-semibold text-[#1E40AF] dark:text-cyan-300">
              {isReconstructMode
                ? "Ready to confirm — review before speaking"
                : "Selected reply draft — confirm to speak and add to conversation"}
            </p>
            {selectedDraftTargetTurn && (
              <p className="text-sm text-slate-700 dark:text-slate-300 truncate">
                {isReconstructMode ? "From your speech" : "Replying to"}{" "}
                <span className="font-mono-tabular">
                  {formatTurnLabel(selectedDraftTargetTurn)}
                </span>
                : “{formatTurnSnippet(selectedDraftTargetTurn.text, 90)}”
              </p>
            )}
            <p className="text-xl leading-relaxed font-semibold text-[#0B1B36] dark:text-white pt-0.5 break-words">
              {selectedResponse}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2.5 shrink-0">
            <button
              type="button"
              onClick={onConfirmSelected}
              className="inline-flex items-center justify-center gap-2 min-h-12 px-6 py-3 rounded-xl text-base font-semibold text-white bg-[#1D4ED8] hover:bg-[#1E40AF] active:bg-[#0B1B36] dark:bg-[#2563EB] dark:hover:bg-[#3B82F6] transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1D4ED8] whitespace-nowrap shrink-0 cursor-pointer shadow-xs"
            >
              <CheckCircle2 className="w-5 h-5 shrink-0" aria-hidden="true" />
              <span>
                {isReconstructMode
                  ? "Confirm Intended Message"
                  : "Confirm I Said This"}
              </span>
            </button>
            <button
              type="button"
              onClick={() => void handleCopySelected()}
              className="inline-flex items-center justify-center gap-2 min-h-12 px-4 py-3 rounded-xl text-base font-semibold text-[#0B1B36] dark:text-slate-100 bg-white dark:bg-[#0D1A33] border border-[#B8D0FA] dark:border-[#2C5292] hover:bg-blue-50 dark:hover:bg-[#162B52] transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1D4ED8] whitespace-nowrap shrink-0 cursor-pointer"
            >
              {copied ? (
                <Check className="w-4 h-4 text-emerald-700 dark:text-emerald-400" aria-hidden="true" />
              ) : (
                <Copy className="w-4 h-4" aria-hidden="true" />
              )}
              <span>{copied ? "Copied" : "Copy"}</span>
            </button>
            <button
              type="button"
              onClick={onClearSelected}
              aria-label="Discard selected draft"
              className="inline-flex items-center justify-center min-w-12 min-h-12 rounded-xl text-slate-700 dark:text-slate-200 bg-white dark:bg-[#0D1A33] border border-slate-300 dark:border-[#243B63] hover:bg-slate-100 dark:hover:bg-[#162B52] hover:text-slate-900 dark:hover:text-white transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1D4ED8] shrink-0 cursor-pointer"
            >
              <X className="w-5 h-5" aria-hidden="true" />
            </button>
          </div>
        </div>
      )}

      {lastConfirmedResponse && !selectedResponse && (
        <div
          aria-live="polite"
          className="nt-section-enter bg-emerald-50 dark:bg-emerald-950/60 border border-emerald-300 dark:border-emerald-700/60 rounded-xl px-4 py-3.5 flex items-center justify-between gap-4"
        >
          <div className="flex items-center gap-3 min-w-0">
            <CheckCircle2
              className="w-5 h-5 text-emerald-700 dark:text-emerald-400 shrink-0"
              aria-hidden="true"
            />
            <p className="text-base text-emerald-950 dark:text-emerald-100 truncate">
              {isReconstructMode
                ? "Confirmed message:"
                : "Confirmed reply:"}{" "}
              <span className="font-semibold">“{lastConfirmedResponse}”</span>
            </p>
          </div>
          <button
            type="button"
            onClick={onDismissConfirmedNotice}
            aria-label="Dismiss confirmation notice"
            className="inline-flex items-center justify-center min-w-12 min-h-12 rounded-xl text-emerald-800 dark:text-emerald-200 hover:bg-emerald-100 dark:hover:bg-emerald-900/60 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-emerald-700 shrink-0 cursor-pointer"
          >
            <X className="w-5 h-5" aria-hidden="true" />
          </button>
        </div>
      )}

      {error && (
        <div
          role="alert"
          className="bg-red-50 dark:bg-red-950/50 border border-red-200 dark:border-red-800/70 rounded-xl p-4 sm:p-5 flex items-start justify-between gap-4"
        >
          <div className="flex items-start gap-3 min-w-0">
            <AlertCircle
              className="w-5 h-5 text-red-700 dark:text-red-400 shrink-0 mt-0.5"
              aria-hidden="true"
            />
            <div className="min-w-0">
              <p className="text-base font-semibold text-red-900 dark:text-red-200">
                {isReconstructMode
                  ? "Reconstruction engine unavailable"
                  : "Suggestion engine unavailable"}
              </p>
              <p className="text-base text-red-800 dark:text-red-300 mt-1 leading-relaxed">
                {error.message}
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onDismissError}
            aria-label="Dismiss suggestion error"
            className="inline-flex items-center justify-center min-w-12 min-h-12 rounded-xl text-red-700 dark:text-red-300 hover:bg-red-100 dark:hover:bg-red-900/50 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-red-700 shrink-0 cursor-pointer"
          >
            <X className="w-5 h-5" aria-hidden="true" />
          </button>
        </div>
      )}

      {status === "evaluating" ? (
        <div className="space-y-4" aria-busy="true">
          <div className="space-y-2">
            <p className="text-base font-medium text-[#0B1B36] dark:text-slate-100">
              {isReconstructMode
                ? "Reconstructing your message…"
                : "Finding clear reply options…"}
            </p>
            <div
              aria-hidden="true"
              className="h-1.5 w-full rounded-full bg-[#E5ECF4] dark:bg-[#162947] overflow-hidden"
            >
              <div className="h-full w-2/5 rounded-full bg-cyan-600 dark:bg-cyan-400 nt-progress-sweep" />
            </div>
          </div>

          {targetTurn && (
            <div className="bg-[#F4F7FB] dark:bg-[#101F3A] rounded-xl px-4 py-3.5">
              <p className="text-sm font-semibold text-slate-700 dark:text-slate-300">
                {isReconstructMode ? "Recognized speech (raw ASR)" : "Evaluating"}{" "}
                <span className="font-mono-tabular text-slate-600 dark:text-slate-400 ml-1">
                  {formatTurnLabel(targetTurn)}
                </span>
              </p>
              <p className="text-lg text-[#0B1B36] dark:text-white mt-1">
                “{formatTurnSnippet(targetTurn.text, 160)}”
              </p>
            </div>
          )}

          <div className="divide-y divide-[#E6EDF6] dark:divide-[#192B4A] border-y border-[#E6EDF6] dark:border-[#192B4A]">
            {(isReconstructMode ? [1, 2] : [1, 2, 3]).map((row) => (
              <div key={row} className="py-4 space-y-2.5">
                <div className="h-4 w-40 bg-slate-200 dark:bg-slate-800 rounded animate-pulse motion-reduce:animate-none" />
                <div className="h-5 w-4/5 bg-slate-100 dark:bg-slate-800/60 rounded animate-pulse motion-reduce:animate-none" />
              </div>
            ))}
          </div>
        </div>
      ) : hasReconstructionOutput ? (
        <div className="nt-section-enter space-y-4">
          {/* Layer 1: Recognized speech */}
          {activeTarget && (
            <div className="bg-[#F4F7FB] dark:bg-[#101F3A] rounded-xl px-4 py-3.5">
              {isReconstructMode ? (
                <>
                  <div className="flex flex-wrap items-center justify-between gap-2 text-sm text-slate-600 dark:text-slate-400">
                    <span className="font-semibold text-[#0B1B36] dark:text-slate-100">
                      Recognized speech (raw ASR)
                    </span>
                    <span className="font-mono-tabular">
                      {formatTurnLabel(activeTarget)}
                    </span>
                  </div>
                  <p className="text-lg text-[#0B1B36] dark:text-white mt-1 break-words">
                    “{formatTurnSnippet(activeTarget.text, 180)}”
                  </p>
                </>
              ) : (
                <p className="text-base text-slate-700 dark:text-slate-300">
                  <span className="font-semibold text-[#0B1B36] dark:text-slate-100">
                    Replying to
                  </span>{" "}
                  <span className="font-mono-tabular text-slate-600 dark:text-slate-400">
                    {formatTurnLabel(activeTarget)}
                  </span>
                  : “{formatTurnSnippet(activeTarget.text)}”
                </p>
              )}
            </div>
          )}

          {/* Layer 2: Uncertainty & Clarification */}
          {isReconstructMode &&
            (uncertaintyLevel === "uncertain" || requiresClarification) && (
              <div
                aria-live="polite"
                className="bg-amber-50 dark:bg-amber-950/50 border border-amber-300 dark:border-amber-700/60 rounded-xl px-4 py-4 flex items-start gap-3"
              >
                <HelpCircle
                  className="w-5 h-5 text-amber-800 dark:text-amber-300 shrink-0 mt-0.5"
                  aria-hidden="true"
                />
                <div className="min-w-0 space-y-1.5">
                  <p className="text-base font-semibold text-amber-950 dark:text-amber-100">
                    {requiresClarification
                      ? "Clarification needed — please check or repeat before using"
                      : "Uncertain recognition — review options carefully before confirming"}
                  </p>
                  {uncertaintyReason && (
                    <p className="text-base text-amber-900 dark:text-amber-200 leading-relaxed">
                      {uncertaintyReason}
                    </p>
                  )}
                  {requiresClarification && clarificationPrompt && (
                    <p className="text-lg font-medium text-[#0B1B36] dark:text-white pt-0.5">
                      {clarificationPrompt}
                    </p>
                  )}
                  {requiresClarification && suggestions.length === 0 && (
                    <div className="pt-2">
                      <button
                        type="button"
                        onClick={onGenerateNow}
                        disabled={!hasFinalizedSpeech}
                        className="inline-flex items-center justify-center gap-2 min-h-12 px-5 py-2.5 rounded-xl text-base font-semibold text-amber-950 dark:text-amber-100 bg-white dark:bg-amber-900/40 border border-amber-400 dark:border-amber-600 hover:bg-amber-100 dark:hover:bg-amber-900/70 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-800 cursor-pointer"
                      >
                        <RefreshCw className="w-4 h-4" aria-hidden="true" />
                        <span>Try Reconstruction Again</span>
                      </button>
                    </div>
                  )}
                </div>
              </div>
            )}

          {suggestions.length > 0 && (
            <div className="space-y-2.5">
              <p className="text-base font-semibold text-[#0B1B36] dark:text-slate-100">
                {isReconstructMode
                  ? "Choose or edit your intended message"
                  : "Choose or edit a reply"}
              </p>
              <ol className="divide-y divide-[#E6EDF6] dark:divide-[#1A2D4F] border-y border-[#E6EDF6] dark:border-[#1A2D4F] -mx-5 sm:-mx-6">
                {suggestions.map((candidate) => {
                  const isEditing = editingId === candidate.id;
                  const isPrimaryRecommendation = isReconstructMode
                    ? candidate.candidateKind !== "alternative"
                    : candidate.rank === 1;
                  const labelText = isReconstructMode
                    ? candidate.candidateKind === "alternative"
                      ? "Alternative interpretation"
                      : "Suggested reconstruction"
                    : `Option ${String(candidate.rank).padStart(2, "0")}`;

                  return (
                    <li
                      key={candidate.id}
                      className={`px-5 sm:px-6 py-4 sm:py-5 transition-colors ${
                        isPrimaryRecommendation
                          ? "bg-[#F5F9FF] dark:bg-[#112446]/80"
                          : "bg-transparent hover:bg-[#F9FBFE] dark:hover:bg-[#0F1E38]"
                      }`}
                    >
                      <div className="flex flex-wrap items-center gap-2 text-sm text-slate-600 dark:text-slate-400 mb-2">
                        <span
                          className={`inline-flex items-center gap-1.5 font-semibold ${
                            isPrimaryRecommendation
                              ? "text-[#1D4ED8] dark:text-cyan-300"
                              : "text-[#0B1B36] dark:text-slate-200"
                          } ${!isReconstructMode ? "font-mono-tabular" : ""}`}
                        >
                          {isPrimaryRecommendation && (
                            <Sparkles
                              className="w-4 h-4 text-cyan-700 dark:text-cyan-300 shrink-0"
                              aria-hidden="true"
                            />
                          )}
                          <span>{labelText}</span>
                        </span>

                        {isReconstructMode && isPrimaryRecommendation && (
                          <>
                            <span aria-hidden="true">·</span>
                            <span className="text-slate-700 dark:text-slate-300">
                              Recommended match (unconfirmed)
                            </span>
                          </>
                        )}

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
                            rows={3}
                            className="w-full rounded-xl border border-slate-300 dark:border-[#2C4672] bg-white dark:bg-[#081121] px-4 py-3 text-lg leading-relaxed text-[#0B1B36] dark:text-white focus:outline-2 focus:outline-[#1D4ED8]"
                          />
                          <div className="flex flex-wrap items-center gap-3">
                            <button
                              type="button"
                              onClick={() => commitEdit(candidate.id)}
                              disabled={!draftText.trim()}
                              className="inline-flex items-center justify-center gap-2 min-h-12 px-5 py-2.5 rounded-xl text-base font-semibold text-white bg-[#1D4ED8] hover:bg-[#1E40AF] dark:bg-[#2563EB] dark:hover:bg-[#3B82F6] disabled:bg-slate-200 dark:disabled:bg-slate-800 disabled:text-slate-500 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1D4ED8] whitespace-nowrap shrink-0 cursor-pointer"
                            >
                              <Check className="w-4 h-4" aria-hidden="true" />
                              <span>Stage Edited Draft</span>
                            </button>
                            <button
                              type="button"
                              onClick={cancelEdit}
                              className="inline-flex items-center justify-center min-h-12 px-5 py-2.5 rounded-xl text-base font-semibold text-slate-700 dark:text-slate-200 bg-white dark:bg-[#11213D] border border-slate-300 dark:border-[#243B63] hover:bg-slate-50 dark:hover:bg-[#172C50] transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-slate-700 whitespace-nowrap shrink-0 cursor-pointer"
                            >
                              Cancel
                            </button>
                          </div>
                        </div>
                      ) : (
                        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
                          <p className="text-lg sm:text-[19px] leading-relaxed font-medium text-[#0B1B36] dark:text-slate-100 break-words">
                            {candidate.text}
                          </p>

                          <div className="flex flex-wrap items-center gap-2.5 shrink-0">
                            <button
                              type="button"
                              onClick={() => onSelect(candidate)}
                              className="inline-flex items-center justify-center gap-2 min-h-12 px-5 py-2.5 rounded-xl text-base font-semibold text-white bg-[#1D4ED8] hover:bg-[#1E40AF] dark:bg-[#2563EB] dark:hover:bg-[#3B82F6] transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1D4ED8] whitespace-nowrap shrink-0 cursor-pointer"
                            >
                              <Check className="w-4 h-4" aria-hidden="true" />
                              <span>Select</span>
                            </button>

                            <button
                              type="button"
                              onClick={() => beginEdit(candidate)}
                              className="inline-flex items-center justify-center gap-2 min-h-12 px-4 py-2.5 rounded-xl text-base font-semibold text-[#0B1B36] dark:text-slate-100 bg-white dark:bg-[#11213D] border border-slate-300 dark:border-[#243B63] hover:bg-slate-50 dark:hover:bg-[#172C50] transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1D4ED8] whitespace-nowrap shrink-0 cursor-pointer"
                            >
                              <Pencil className="w-4 h-4" aria-hidden="true" />
                              <span>Edit</span>
                            </button>

                            <button
                              type="button"
                              onClick={() => onReject(candidate.id)}
                              aria-label={`Reject option ${candidate.rank}`}
                              className="inline-flex items-center justify-center gap-1.5 min-h-12 px-4 py-2.5 rounded-xl text-base font-medium text-slate-700 dark:text-slate-300 bg-white dark:bg-[#0D1A33] border border-slate-200 dark:border-[#243B63] hover:text-red-800 dark:hover:text-red-300 hover:border-red-200 dark:hover:border-red-800/70 hover:bg-red-50 dark:hover:bg-red-950/40 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-red-700 whitespace-nowrap shrink-0 cursor-pointer"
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
        <div className="py-2 space-y-2">
          {status === "no_opportunity" && targetTurn && (
            <p className="text-sm font-medium text-slate-600 dark:text-slate-400">
              {isReconstructMode ? "Recognized speech" : "Evaluated"}{" "}
              <span className="font-mono-tabular text-[#0B1B36] dark:text-slate-200">
                {formatTurnLabel(targetTurn)}
              </span>
              : “{formatTurnSnippet(targetTurn.text)}”
            </p>
          )}
          <p className="text-[17px] text-slate-600 dark:text-slate-300 leading-relaxed">
            {status === "no_opportunity"
              ? opportunityReason ||
                (isReconstructMode
                  ? "No intended message reconstruction was produced for the latest utterance."
                  : "No reply needed for the latest turn. Reply options appear automatically when your partner asks a question or invites a response.")
              : isReconstructMode
                ? "Press and hold “Hold to reconstruct” while speaking. Reconstructed options will appear here for you to select, edit, and confirm."
                : "Press Start Listening when your conversation partner is speaking, or press and hold “Hold to reconstruct” to speak your own message."}
          </p>
        </div>
      )}
    </section>
  );
}
