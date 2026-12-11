import { useEffect } from "react";
import {
  AlertCircle,
  CheckCircle2,
  KeyRound,
  MicOff,
  WifiOff,
  X,
} from "lucide-react";
import { FinalizedTranscriptPanel } from "./components/FinalizedTranscriptPanel";
import { ListeningControls } from "./components/ListeningControls";
import { LiveTranscriptPanel } from "./components/LiveTranscriptPanel";
import { MicDiagnostics } from "./components/MicDiagnostics";
import { SuggestionPanel } from "./components/SuggestionPanel";
import { useResponseSuggestions } from "./hooks/useResponseSuggestions";
import { useSpeechTranscription } from "./hooks/useSpeechTranscription";
import type { ListeningStatus, TranscriptionErrorCategory } from "./types/transcription";

function getStatusSummary(status: ListeningStatus): {
  label: string;
  toneClass: string;
} {
  switch (status) {
    case "listening":
      return {
        label: "Listening · Microphone active",
        toneClass: "text-emerald-800",
      };
    case "requesting_permission":
      return {
        label: "Requesting microphone access",
        toneClass: "text-blue-800",
      };
    case "connecting":
      return {
        label: "Connecting to AssemblyAI",
        toneClass: "text-blue-800",
      };
    case "stopping":
      return {
        label: "Closing session",
        toneClass: "text-slate-700",
      };
    case "error":
      return {
        label: "Attention needed",
        toneClass: "text-red-700",
      };
    case "idle":
    default:
      return {
        label: "Ready · Microphone off",
        toneClass: "text-slate-600",
      };
  }
}

function ErrorCategoryIcon({
  category,
}: {
  category: TranscriptionErrorCategory;
}) {
  switch (category) {
    case "permission":
      return <MicOff className="w-5 h-5 text-red-700 shrink-0" aria-hidden="true" />;
    case "auth":
      return <KeyRound className="w-5 h-5 text-red-700 shrink-0" aria-hidden="true" />;
    case "connection":
      return <WifiOff className="w-5 h-5 text-red-700 shrink-0" aria-hidden="true" />;
    case "audio":
    default:
      return <AlertCircle className="w-5 h-5 text-red-700 shrink-0" aria-hidden="true" />;
  }
}

export default function App() {
  const {
    status,
    isMicActive,
    micLevel,
    partialTranscript,
    utterances,
    error,
    startListening,
    stopListening,
    clearTranscript,
    dismissError,
  } = useSpeechTranscription();

  const {
    liveContext,
    confirmedRepliesCount,
    status: suggestionStatus,
    contextSummary,
    opportunityReason,
    suggestions,
    selectedResponse,
    lastConfirmedResponse,
    error: suggestionError,
    selectSuggestion,
    saveEditedSuggestion,
    confirmSelectedResponse,
    rejectSuggestion,
    generateNow,
    clearSelectedResponse,
    dismissConfirmedNotice,
    dismissError: dismissSuggestionError,
    resetSuggestions,
  } = useResponseSuggestions({
    utterances,
    partialTranscript,
  });

  const handleClearAll = () => {
    clearTranscript();
    resetSuggestions();
  };

  useEffect(() => {
    const clientBundleId =
      typeof __NEUROTALK_BUNDLE_ID__ === "string"
        ? __NEUROTALK_BUNDLE_ID__
        : "unknown";
    let cancelled = false;

    void fetch("/api/health", { cache: "no-store", redirect: "manual" })
      .then(async (res) => {
        if (cancelled) return;
        if (res.type === "opaqueredirect" || (res.status >= 300 && res.status < 400)) {
          console.warn("[NeuroTalk version] /api/health redirected by preview proxy", {
            clientBundleId,
            status: res.status,
            responseType: res.type,
          });
          return;
        }
        const data = (await res.json().catch(() => null)) as {
          serverBootId?: string;
          startedAt?: string;
          mode?: string;
        } | null;
        if (cancelled || !data) return;
        const versionMatch =
          Boolean(data.serverBootId) && data.serverBootId === clientBundleId;
        if (!versionMatch && data.mode === "development") {
          console.warn("[NeuroTalk version] Preview bundle differs from running server", {
            clientBundleId,
            serverBootId: data.serverBootId,
            serverStartedAt: data.startedAt,
            mode: data.mode,
          });
        } else {
          console.info("[NeuroTalk version]", {
            clientBundleId,
            serverBootId: data.serverBootId ?? null,
            serverStartedAt: data.startedAt ?? null,
            mode: data.mode ?? null,
            versionMatch,
          });
        }
      })
      .catch(() => {
        // Ignore transient health check errors
      });

    return () => {
      cancelled = true;
    };
  }, []);

  const statusSummary = getStatusSummary(status);
  const hasTranscriptContent =
    partialTranscript.length > 0 ||
    utterances.length > 0 ||
    suggestions.length > 0 ||
    selectedResponse !== null ||
    confirmedRepliesCount > 0 ||
    lastConfirmedResponse !== null;

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      <header className="bg-white border-b border-slate-200">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-8">
          <a
            href="/"
            className="text-xl font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-blue-700 rounded"
          >
            NeuroTalk
          </a>

          <div
            className="flex items-center gap-2.5 text-sm font-medium whitespace-nowrap shrink-0"
            role="status"
            aria-live="polite"
          >
            {isMicActive ? (
              <span
                className="w-2.5 h-2.5 rounded-full bg-emerald-600 animate-pulse motion-reduce:animate-none shrink-0"
                aria-hidden="true"
              />
            ) : status === "error" ? (
              <AlertCircle
                className="w-4 h-4 text-red-700 shrink-0"
                aria-hidden="true"
              />
            ) : (
              <CheckCircle2
                className="w-4 h-4 text-slate-400 shrink-0"
                aria-hidden="true"
              />
            )}
            <span className={statusSummary.toneClass}>
              {statusSummary.label}
            </span>
          </div>
        </div>
      </header>

      <main className="flex-1 max-w-6xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-end sm:justify-between gap-2">
          <div>
            <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900 [text-wrap:balance]">
              Live English Speech Transcription
            </h1>
            <p className="text-base text-slate-600 mt-1 max-w-2xl">
              Follow spoken conversation in real time with clear partial captions
              and an ordered record of completed utterances.
            </p>
          </div>
          <p className="text-xs text-slate-500 whitespace-nowrap shrink-0">
            English · Real-time streaming
          </p>
        </div>

        <ListeningControls
          status={status}
          isMicActive={isMicActive}
          micLevel={micLevel}
          hasTranscriptContent={hasTranscriptContent}
          onStart={() => void startListening()}
          onStop={() => void stopListening()}
          onClear={handleClearAll}
        />

        <MicDiagnostics />

        {error && (
          <div
            role="alert"
            className="bg-red-50 border border-red-200 rounded-xl p-4 sm:p-5 flex items-start justify-between gap-4"
          >
            <div className="flex items-start gap-3 min-w-0">
              <div className="mt-0.5">
                <ErrorCategoryIcon category={error.category} />
              </div>
              <div className="min-w-0">
                <h2 className="text-sm font-semibold text-red-900">
                  {error.title}
                </h2>
                <p className="text-sm text-red-800 mt-1 leading-relaxed">
                  {error.message}
                </p>
              </div>
            </div>

            <button
              type="button"
              onClick={dismissError}
              aria-label="Dismiss error message"
              className="inline-flex items-center justify-center w-10 h-10 rounded-lg text-red-700 hover:bg-red-100 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-red-700 shrink-0 cursor-pointer"
            >
              <X className="w-4 h-4" aria-hidden="true" />
            </button>
          </div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
          <div className="lg:col-span-5">
            <LiveTranscriptPanel
              status={status}
              partialTranscript={partialTranscript}
            />
          </div>

          <div className="lg:col-span-7">
            <FinalizedTranscriptPanel utterances={utterances} />
          </div>
        </div>

        <SuggestionPanel
          liveContext={liveContext}
          confirmedRepliesCount={confirmedRepliesCount}
          status={suggestionStatus}
          contextSummary={contextSummary}
          opportunityReason={opportunityReason}
          suggestions={suggestions}
          selectedResponse={selectedResponse}
          lastConfirmedResponse={lastConfirmedResponse}
          error={suggestionError}
          hasFinalizedSpeech={utterances.length > 0}
          onSelect={selectSuggestion}
          onSaveEdit={saveEditedSuggestion}
          onConfirmSelected={confirmSelectedResponse}
          onReject={rejectSuggestion}
          onGenerateNow={generateNow}
          onClearSelected={clearSelectedResponse}
          onDismissConfirmedNotice={dismissConfirmedNotice}
          onDismissError={dismissSuggestionError}
        />
      </main>
    </div>
  );
}
