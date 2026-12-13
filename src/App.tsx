import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  AudioLines,
  CheckCircle2,
  ChevronDown,
  Code2,
  KeyRound,
  Loader2,
  MicOff,
  Moon,
  SlidersHorizontal,
  Sun,
  Volume2,
  WifiOff,
  X,
} from "lucide-react";
import { ConfirmedMessagesPanel } from "./components/ConfirmedMessagesPanel";
import { FinalizedTranscriptPanel } from "./components/FinalizedTranscriptPanel";
import { ListeningControls } from "./components/ListeningControls";
import { LiveTranscriptPanel } from "./components/LiveTranscriptPanel";
import { MicDiagnostics } from "./components/MicDiagnostics";
import { SuggestionPanel } from "./components/SuggestionPanel";
import { WellknownDiscoveryPanel } from "./components/WellknownDiscoveryPanel";
import { usePushToReconstruct } from "./hooks/usePushToReconstruct";
import { useResponseSuggestions } from "./hooks/useResponseSuggestions";
import {
  KOKORO_CONFIRMED_ENGLISH_VOICES,
  TTS_UNSUPPORTED_MESSAGE,
  useSpeechSynthesis,
  type KokoroVoiceId,
} from "./hooks/useSpeechSynthesis";
import { useSpeechTranscription } from "./hooks/useSpeechTranscription";
import type { SuggestionMode } from "./types/suggestions";
import type {
  ListeningStatus,
  TranscriptionErrorCategory,
} from "./types/transcription";

const THEME_STORAGE_KEY = "neurotalk-theme";

function readInitialDarkMode(): boolean {
  if (typeof document !== "undefined") {
    return document.documentElement.classList.contains("dark");
  }
  return false;
}

function getStatusSummary(
  status: ListeningStatus,
  mode: SuggestionMode,
): {
  label: string;
  toneClass: string;
} {
  switch (status) {
    case "listening":
      return {
        label:
          mode === "reconstruct"
            ? "Listening · Reconstructing speech"
            : "Listening · Partner Reply",
        toneClass: "text-emerald-800 dark:text-emerald-300",
      };
    case "requesting_permission":
      return {
        label: "Requesting microphone access",
        toneClass: "text-[#1D4ED8] dark:text-cyan-300",
      };
    case "connecting":
      return {
        label: "Connecting live speech",
        toneClass: "text-[#1D4ED8] dark:text-cyan-300",
      };
    case "stopping":
      return {
        label: "Closing session",
        toneClass: "text-slate-700 dark:text-slate-300",
      };
    case "error":
      return {
        label: "Attention needed",
        toneClass: "text-red-700 dark:text-red-400",
      };
    case "idle":
    default:
      return {
        label:
          mode === "reconstruct"
            ? "Ready · Reconstruction mode"
            : "Ready · Partner Reply",
        toneClass: "text-slate-700 dark:text-slate-300",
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
      return (
        <MicOff
          className="w-5 h-5 text-red-700 dark:text-red-400 shrink-0"
          aria-hidden="true"
        />
      );
    case "auth":
      return (
        <KeyRound
          className="w-5 h-5 text-red-700 dark:text-red-400 shrink-0"
          aria-hidden="true"
        />
      );
    case "connection":
      return (
        <WifiOff
          className="w-5 h-5 text-red-700 dark:text-red-400 shrink-0"
          aria-hidden="true"
        />
      );
    case "audio":
    default:
      return (
        <AlertCircle
          className="w-5 h-5 text-red-700 dark:text-red-400 shrink-0"
          aria-hidden="true"
        />
      );
  }
}

export interface AppProps {
  initialSettingsOpen?: boolean;
  initialDevIntegrationsOpen?: boolean;
}

export default function App({
  initialSettingsOpen = false,
  initialDevIntegrationsOpen = false,
}: AppProps) {
  const retainUtteranceAudioRef = useRef(true);
  const [isSettingsOpen, setIsSettingsOpen] = useState(initialSettingsOpen);
  const [isDevIntegrationsOpen, setIsDevIntegrationsOpen] = useState(
    initialDevIntegrationsOpen,
  );
  const [isDarkMode, setIsDarkMode] = useState<boolean>(readInitialDarkMode);

  useEffect(() => {
    if (typeof document === "undefined") return;
    document.documentElement.classList.toggle("dark", isDarkMode);
    try {
      window.localStorage.setItem(
        THEME_STORAGE_KEY,
        isDarkMode ? "dark" : "light",
      );
    } catch {
      // Ignore storage access failures in restricted environments
    }
  }, [isDarkMode]);

  const toggleTheme = useCallback(() => {
    setIsDarkMode((prev) => !prev);
  }, []);

  const {
    status,
    isMicActive,
    micLevel,
    partialTranscript,
    utterances,
    error,
    startListening,
    stopListening,
    setAudioInputPaused,
    flushAudioAndFinalizeTurn,
    clearTranscript,
    dismissError,
    getContinuationGroupAudio,
  } = useSpeechTranscription({
    shouldRetainUtteranceAudio: () => retainUtteranceAudioRef.current,
  });

  const {
    mode,
    setMode,
    utteranceModes,
    replacedUtteranceKeys,
    liveContext,
    confirmedMessages,
    confirmedRepliesCount,
    roleOverrides,
    hasPartnerSpeech,
    status: suggestionStatus,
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
    error: suggestionError,
    selectSuggestion,
    saveEditedSuggestion,
    confirmSelectedResponse,
    rejectSuggestion,
    toggleUtteranceRole,
    generateNow,
    flushPendingBuffer,
    cancelUnconfirmedReconstruction,
    clearSelectedResponse,
    dismissConfirmedNotice,
    dismissError: dismissSuggestionError,
    resetSuggestions,
  } = useResponseSuggestions({
    utterances,
    partialTranscript,
    listeningStatus: status,
    getContinuationGroupAudio,
  });

  retainUtteranceAudioRef.current = mode === "reconstruct";

  const {
    phase: pushPhase,
    isTemporaryReconstruct,
    startHold,
    releaseHold,
    interruptHold,
    completeConfirmation,
    cancelTemporary,
  } = usePushToReconstruct({
    listeningStatus: status,
    utterances,
    suggestionStatus,
    requiresClarification,
    hasSuggestionError: Boolean(suggestionError),
    setMode,
    startListening,
    stopListening,
    setAudioInputPaused,
    flushAudioAndFinalizeTurn,
    flushPendingBuffer,
    cancelUnconfirmedReconstruction,
  });

  const {
    isSupported: isTtsSupported,
    engine: ttsEngine,
    activeDevice: ttsDevice,
    phase: ttsPhase,
    activeMessageId,
    speakingMessageId,
    spokenMessageIds,
    blockedAutoplayMessageId,
    selectedVoice,
    isPreloading: isTtsPreloading,
    isModelReady: isTtsModelReady,
    modelProgress,
    fallbackNotice,
    autoplayBlockedNotice,
    ttsError,
    speakMessage,
    stopSpeaking,
    setSelectedVoice,
    clearAudioCache,
    dismissTtsError,
    dismissFallbackNotice,
    dismissAutoplayBlockedNotice,
  } = useSpeechSynthesis();

  const handleConfirmSelected = useCallback(() => {
    const confirmedTurn = confirmSelectedResponse();
    if (confirmedTurn) {
      speakMessage(confirmedTurn, { isAutoPlayback: true });
      completeConfirmation();
    }
  }, [confirmSelectedResponse, speakMessage, completeConfirmation]);

  const handleDismissSuggestionError = useCallback(() => {
    if (isTemporaryReconstruct) {
      cancelTemporary();
      return;
    }
    dismissSuggestionError();
  }, [isTemporaryReconstruct, cancelTemporary, dismissSuggestionError]);

  const handleModeChange = useCallback(
    (nextMode: SuggestionMode) => {
      if (nextMode === "reply" && isTemporaryReconstruct) {
        cancelTemporary();
        return;
      }
      setMode(nextMode);
    },
    [isTemporaryReconstruct, cancelTemporary, setMode],
  );

  const handleClearAll = () => {
    if (isTemporaryReconstruct) {
      cancelTemporary();
    }
    stopSpeaking();
    clearAudioCache();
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
        if (
          res.type === "opaqueredirect" ||
          (res.status >= 300 && res.status < 400)
        ) {
          console.warn(
            "[NeuroTalk version] /api/health redirected by preview proxy",
            {
              clientBundleId,
              status: res.status,
              responseType: res.type,
            },
          );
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
          console.warn(
            "[NeuroTalk version] Preview bundle differs from running server",
            {
              clientBundleId,
              serverBootId: data.serverBootId,
              serverStartedAt: data.startedAt,
              mode: data.mode,
            },
          );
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

  const statusSummary = getStatusSummary(status, mode);
  const hasTranscriptContent =
    partialTranscript.length > 0 ||
    utterances.length > 0 ||
    suggestions.length > 0 ||
    selectedResponse !== null ||
    confirmedRepliesCount > 0 ||
    lastConfirmedResponse !== null;

  return (
    <div className="min-h-screen bg-[#F3F6FB] dark:bg-[#060D1A] text-slate-900 dark:text-slate-100 flex flex-col transition-colors duration-200">
      <header className="bg-white/95 dark:bg-[#091326]/95 backdrop-blur-sm border-b border-[#DCE4EF] dark:border-[#1E3254] transition-colors duration-200">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 min-h-18 py-3 flex items-center justify-between gap-4 sm:gap-8">
          <a
            href="/"
            className="inline-flex items-center gap-3 text-xl font-bold tracking-tight text-[#0B1B36] dark:text-white whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-[#1D4ED8] rounded-lg"
          >
            <img
              src="/assets/logo-light.png"
              alt=""
              width={44}
              height={36}
              className="h-9 w-auto rounded-lg object-contain shrink-0 block dark:hidden"
            />
            <img
              src="/assets/logo-dark.png"
              alt=""
              width={44}
              height={36}
              className="h-9 w-auto rounded-lg object-contain shrink-0 hidden dark:block"
            />
            <span>NeuroTalk</span>
          </a>

          <div className="flex items-center gap-2.5 sm:gap-4 shrink-0">
            {isTtsSupported &&
              ttsEngine === "kokoro" &&
              isTtsPreloading &&
              !isTtsModelReady && (
                <div
                  role="status"
                  aria-live="polite"
                  className="hidden md:inline-flex items-center gap-2 text-sm font-medium text-slate-600 dark:text-slate-300 whitespace-nowrap"
                >
                  <Loader2
                    className="w-4 h-4 text-[#1D4ED8] dark:text-cyan-300 animate-spin motion-reduce:animate-none shrink-0"
                    aria-hidden="true"
                  />
                  <span>
                    Preparing voice
                    {typeof modelProgress?.progress === "number"
                      ? ` (${modelProgress.progress}%)`
                      : "…"}
                  </span>
                </div>
              )}

            <div
              className="hidden sm:flex items-center gap-2 text-sm font-semibold whitespace-nowrap shrink-0"
              role="status"
              aria-live="polite"
            >
              {isMicActive ? (
                <AudioLines
                  className="w-4 h-4 text-emerald-700 dark:text-emerald-400 shrink-0"
                  aria-hidden="true"
                />
              ) : status === "error" ? (
                <AlertCircle
                  className="w-4 h-4 text-red-700 dark:text-red-400 shrink-0"
                  aria-hidden="true"
                />
              ) : status === "connecting" ||
                status === "requesting_permission" ? (
                <Loader2
                  className="w-4 h-4 text-[#1D4ED8] dark:text-cyan-300 animate-spin motion-reduce:animate-none shrink-0"
                  aria-hidden="true"
                />
              ) : (
                <CheckCircle2
                  className="w-4 h-4 text-slate-500 dark:text-slate-400 shrink-0"
                  aria-hidden="true"
                />
              )}
              <span className={statusSummary.toneClass}>
                {statusSummary.label}
              </span>
            </div>

            <button
              type="button"
              onClick={toggleTheme}
              aria-pressed={isDarkMode}
              aria-label={
                isDarkMode ? "Switch to light mode" : "Switch to dark mode"
              }
              className="inline-flex items-center justify-center gap-2 min-h-12 px-3.5 py-2.5 rounded-xl text-sm font-semibold bg-white dark:bg-[#11213D] text-[#0B1B36] dark:text-slate-100 border border-[#CBD5E1] dark:border-[#243B63] hover:bg-slate-50 dark:hover:bg-[#172C50] transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1D4ED8] whitespace-nowrap shrink-0 cursor-pointer"
            >
              {isDarkMode ? (
                <Sun className="w-4 h-4 text-amber-300 shrink-0" aria-hidden="true" />
              ) : (
                <Moon className="w-4 h-4 text-[#0B1B36] shrink-0" aria-hidden="true" />
              )}
              <span>{isDarkMode ? "Light" : "Dark"}</span>
            </button>

            <button
              type="button"
              onClick={() => setIsSettingsOpen((prev) => !prev)}
              aria-expanded={isSettingsOpen}
              aria-controls="neurotalk-settings-panel"
              className={`inline-flex items-center justify-center gap-2 min-h-12 px-4 py-2.5 rounded-xl text-sm font-semibold border transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1D4ED8] whitespace-nowrap shrink-0 cursor-pointer ${
                isSettingsOpen
                  ? "bg-[#0B1B36] text-white border-[#0B1B36] dark:bg-[#2563EB] dark:border-[#2563EB]"
                  : "bg-white dark:bg-[#11213D] text-[#0B1B36] dark:text-slate-100 border-[#CBD5E1] dark:border-[#243B63] hover:bg-slate-50 dark:hover:bg-[#172C50]"
              }`}
            >
              <SlidersHorizontal className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span>Settings</span>
            </button>
          </div>
        </div>
      </header>

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-6 sm:py-8 space-y-6">
        {isSettingsOpen && (
          <section
            id="neurotalk-settings-panel"
            aria-label="Voice settings and microphone diagnostics"
            className="nt-section-enter bg-white dark:bg-[#0C172B] border border-[#DCE4EF] dark:border-[#1E3254] rounded-2xl p-5 sm:p-6 space-y-6 transition-colors duration-200"
          >
            <div className="flex items-center justify-between gap-4 pb-4 border-b border-[#E6EDF6] dark:border-[#192B4A]">
              <div>
                <h2 className="text-xl font-semibold text-[#0B1B36] dark:text-slate-100 tracking-tight">
                  Audio & Voice Settings
                </h2>
                <p className="text-base text-slate-600 dark:text-slate-400 mt-0.5">
                  Configure speech playback voice and test microphone access
                </p>
              </div>
              <button
                type="button"
                onClick={() => setIsSettingsOpen(false)}
                aria-label="Close audio and voice settings"
                className="inline-flex items-center justify-center min-w-12 min-h-12 rounded-xl text-slate-700 dark:text-slate-200 bg-slate-100 dark:bg-[#11213D] hover:bg-slate-200 dark:hover:bg-[#192E52] transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1D4ED8] shrink-0 cursor-pointer"
              >
                <X className="w-5 h-5" aria-hidden="true" />
              </button>
            </div>

            <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4 pb-5 border-b border-[#E6EDF6] dark:border-[#192B4A]">
              <div className="flex items-start gap-3">
                <span
                  className="inline-flex items-center justify-center w-10 h-10 rounded-xl bg-[#F0F6FF] dark:bg-[#112446] border border-[#C7DAFA] dark:border-[#2C5292] text-[#1D4ED8] dark:text-cyan-300 shrink-0"
                  aria-hidden="true"
                >
                  <Volume2 className="w-5 h-5" />
                </span>
                <div>
                  <p className="text-base font-semibold text-[#0B1B36] dark:text-slate-100">
                    Voice Playback Engine
                  </p>
                  <p className="text-sm text-slate-600 dark:text-slate-400 mt-0.5">
                    {!isTtsSupported
                      ? TTS_UNSUPPORTED_MESSAGE
                      : ttsEngine === "browser_fallback"
                        ? "Using browser SpeechSynthesis fallback for confirmed messages."
                        : isTtsModelReady
                          ? `Local Kokoro-82M voice ready${ttsDevice ? ` (${ttsDevice === "webgpu" ? "WebGPU" : "WASM"})` : ""}. Confirmed messages play automatically.`
                          : isTtsPreloading
                            ? `Preparing local Kokoro-82M voice${typeof modelProgress?.progress === "number" ? ` (${modelProgress.progress}%)` : "…"}`
                            : "Local Kokoro-82M voice will load automatically when needed."}
                  </p>
                </div>
              </div>

              {isTtsSupported && ttsEngine === "kokoro" && (
                <label className="inline-flex items-center gap-3 text-base font-semibold text-[#0B1B36] dark:text-slate-100 shrink-0">
                  <span>Speaking voice</span>
                  <select
                    aria-label="Preferred Kokoro speech voice"
                    value={selectedVoice}
                    onChange={(e) =>
                      setSelectedVoice(e.target.value as KokoroVoiceId)
                    }
                    className="min-h-12 px-4 py-2.5 rounded-xl border border-slate-300 dark:border-[#243B63] bg-white dark:bg-[#11213D] text-base font-medium text-[#0B1B36] dark:text-slate-100 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1D4ED8] cursor-pointer"
                  >
                    {KOKORO_CONFIRMED_ENGLISH_VOICES.map((voice) => (
                      <option key={voice.id} value={voice.id}>
                        {voice.label}
                      </option>
                    ))}
                  </select>
                </label>
              )}
            </div>

            <MicDiagnostics />

            <div className="pt-5 border-t border-[#E6EDF6] dark:border-[#192B4A] space-y-4">
              <button
                type="button"
                onClick={() => setIsDevIntegrationsOpen((prev) => !prev)}
                aria-expanded={isDevIntegrationsOpen}
                aria-controls="neurotalk-dev-integrations-panel"
                className="w-full flex items-center justify-between gap-4 min-h-12 px-4 py-3 rounded-xl bg-[#F8FAFE] dark:bg-[#091223] border border-[#DCE4EF] dark:border-[#1E3254] hover:bg-slate-100/80 dark:hover:bg-[#11213D] transition-colors text-left focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1D4ED8] cursor-pointer"
              >
                <div className="flex items-start gap-3 min-w-0">
                  <span
                    className="inline-flex items-center justify-center w-10 h-10 rounded-xl bg-white dark:bg-[#112446] border border-[#DCE4EF] dark:border-[#2C5292] text-[#0B1B36] dark:text-cyan-300 shrink-0"
                    aria-hidden="true"
                  >
                    <Code2 className="w-5 h-5" />
                  </span>
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-base font-semibold text-[#0B1B36] dark:text-slate-100">
                        Developer & Integrations
                      </span>
                      <span className="inline-flex items-center px-2 py-0.5 rounded-md text-xs font-semibold bg-slate-200/80 dark:bg-[#172C50] text-slate-700 dark:text-slate-300">
                        Advanced · Developer-facing
                      </span>
                    </div>
                    <p className="text-sm text-slate-600 dark:text-slate-400 mt-0.5">
                      Optional developer directory lookup via Wellknown (does
                      not affect speech transcription, reconstruction, or TTS)
                    </p>
                  </div>
                </div>
                <ChevronDown
                  className={`w-5 h-5 text-slate-600 dark:text-slate-300 shrink-0 transition-transform duration-200 ${
                    isDevIntegrationsOpen ? "rotate-180" : ""
                  }`}
                  aria-hidden="true"
                />
              </button>

              {isDevIntegrationsOpen && (
                <div
                  id="neurotalk-dev-integrations-panel"
                  className="nt-section-enter space-y-3"
                >
                  <p className="text-sm text-slate-600 dark:text-slate-300 leading-relaxed">
                    <strong>Wellknown Integration (Developer Feature):</strong>{" "}
                    Queries Wellknown&apos;s public AI agent and MCP registry via{" "}
                    <code className="font-mono text-xs px-1.5 py-0.5 rounded bg-slate-100 dark:bg-[#11213D]">
                      /api/discover-tools
                    </code>{" "}
                    to inspect external speech, audio, and language tools with
                    explicit publisher-declared capabilities, Wellknown-derived
                    tags, and observed reachability checks.
                  </p>
                  <WellknownDiscoveryPanel />
                </div>
              )}
            </div>
          </section>
        )}

        <div className="flex flex-col md:flex-row md:items-end md:justify-between gap-2">
          <div>
            <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-[#0B1B36] dark:text-white [text-wrap:balance]">
              {mode === "reconstruct"
                ? "Speech Reconstruction"
                : "Assisted Conversation"}
            </h1>
            <p className="text-[17px] text-slate-600 dark:text-slate-300 mt-1 max-w-3xl leading-relaxed">
              {mode === "reconstruct"
                ? "Hold to speak naturally, review what NeuroTalk understood, and confirm your intended message to play it aloud."
                : "Hold “Hold to reconstruct” anytime you want to speak, or press “Start Listening” for automatic partner reply options."}
            </p>
          </div>
          <p className="text-sm font-semibold sm:hidden">
            <span className={statusSummary.toneClass}>
              {statusSummary.label}
            </span>
          </p>
        </div>

        {/* Tier 1: Unified Action Stage + Seamless Live Speech Strip */}
        <ListeningControls
          status={status}
          isMicActive={isMicActive}
          micLevel={micLevel}
          hasTranscriptContent={hasTranscriptContent}
          onStart={() => void startListening()}
          onStop={() => void stopListening()}
          onClear={handleClearAll}
          pushPhase={pushPhase}
          onStartHold={startHold}
          onReleaseHold={releaseHold}
          onInterruptHold={interruptHold}
          mode={mode}
          isTemporaryReconstruct={isTemporaryReconstruct}
          onModeChange={handleModeChange}
        >
          <LiveTranscriptPanel
            embedded
            status={status}
            partialTranscript={partialTranscript}
          />
        </ListeningControls>

        {error && (
          <div
            role="alert"
            className="nt-section-enter bg-red-50 dark:bg-red-950/50 border border-red-200 dark:border-red-800/70 rounded-2xl p-4 sm:p-5 flex flex-col sm:flex-row sm:items-start sm:justify-between gap-4"
          >
            <div className="flex items-start gap-3 min-w-0">
              <div className="mt-0.5">
                <ErrorCategoryIcon category={error.category} />
              </div>
              <div className="min-w-0">
                <h2 className="text-base font-semibold text-red-900 dark:text-red-200">
                  {error.title}
                </h2>
                <p className="text-base text-red-800 dark:text-red-300 mt-1 leading-relaxed">
                  {error.message}
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2 shrink-0">
              {(error.category === "permission" || error.category === "audio") &&
                !isSettingsOpen && (
                  <button
                    type="button"
                    onClick={() => setIsSettingsOpen(true)}
                    className="inline-flex items-center justify-center min-h-12 px-4 py-2 rounded-xl text-sm font-semibold text-red-900 dark:text-red-100 bg-white dark:bg-red-900/40 border border-red-300 dark:border-red-700 hover:bg-red-100 dark:hover:bg-red-900/70 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-red-700 whitespace-nowrap cursor-pointer"
                  >
                    Check Microphone
                  </button>
                )}
              <button
                type="button"
                onClick={dismissError}
                aria-label="Dismiss error message"
                className="inline-flex items-center justify-center min-w-12 min-h-12 rounded-xl text-red-700 dark:text-red-300 hover:bg-red-100 dark:hover:bg-red-900/50 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-red-700 shrink-0 cursor-pointer"
              >
                <X className="w-5 h-5" aria-hidden="true" />
              </button>
            </div>
          </div>
        )}

        {/* Tier 2: Unified Seamless Communication Studio */}
        <div className="bg-white dark:bg-[#0C172B] border border-[#DCE4EF] dark:border-[#1E3254] rounded-2xl overflow-hidden grid grid-cols-1 lg:grid-cols-12 transition-colors duration-200">
          <div className="lg:col-span-7 divide-y divide-[#E6EDF6] dark:divide-[#192B4A]">
            <SuggestionPanel
              embedded
              mode={mode}
              liveContext={liveContext}
              confirmedRepliesCount={confirmedRepliesCount}
              status={suggestionStatus}
              targetTurn={targetTurn}
              suggestionsTurn={suggestionsTurn}
              contextSummary={contextSummary}
              opportunityReason={opportunityReason}
              suggestions={suggestions}
              uncertaintyLevel={uncertaintyLevel}
              uncertaintyReason={uncertaintyReason}
              requiresClarification={requiresClarification}
              clarificationPrompt={clarificationPrompt}
              selectedResponse={selectedResponse}
              selectedDraftTargetTurn={selectedDraftTargetTurn}
              lastConfirmedResponse={lastConfirmedResponse}
              error={suggestionError}
              hasFinalizedSpeech={hasPartnerSpeech}
              isTemporaryReconstruct={isTemporaryReconstruct}
              onSelect={selectSuggestion}
              onSaveEdit={saveEditedSuggestion}
              onConfirmSelected={handleConfirmSelected}
              onReject={rejectSuggestion}
              onGenerateNow={generateNow}
              onClearSelected={clearSelectedResponse}
              onDismissConfirmedNotice={dismissConfirmedNotice}
              onDismissError={handleDismissSuggestionError}
              onCancelTemporaryReconstruction={cancelTemporary}
            />

            <ConfirmedMessagesPanel
              embedded
              confirmedMessages={confirmedMessages}
              isTtsSupported={isTtsSupported}
              ttsEngine={ttsEngine}
              activeDevice={ttsDevice}
              ttsPhase={ttsPhase}
              activeMessageId={activeMessageId}
              speakingMessageId={speakingMessageId}
              spokenMessageIds={spokenMessageIds}
              blockedAutoplayMessageId={blockedAutoplayMessageId}
              selectedVoice={selectedVoice}
              isPreloading={isTtsPreloading}
              isModelReady={isTtsModelReady}
              modelProgress={modelProgress}
              fallbackNotice={fallbackNotice}
              autoplayBlockedNotice={autoplayBlockedNotice}
              ttsError={ttsError}
              onSpeak={speakMessage}
              onStop={stopSpeaking}
              onSelectVoice={setSelectedVoice}
              onDismissFallbackNotice={dismissFallbackNotice}
              onDismissAutoplayBlockedNotice={dismissAutoplayBlockedNotice}
              onDismissTtsError={dismissTtsError}
            />
          </div>

          <div className="lg:col-span-5 border-t lg:border-t-0 lg:border-l border-[#E2EAF4] dark:border-[#1E3254] bg-[#F8FAFE] dark:bg-[#091223] transition-colors duration-200">
            <FinalizedTranscriptPanel
              embedded
              utterances={utterances}
              activeMode={mode}
              utteranceModes={utteranceModes}
              replacedUtteranceKeys={replacedUtteranceKeys}
              roleOverrides={roleOverrides}
              onToggleUtteranceRole={toggleUtteranceRole}
            />
          </div>
        </div>
      </main>
    </div>
  );
}
