import { useEffect } from "react";
import {
  AlertCircle,
  Loader2,
  Play,
  RotateCcw,
  Square,
  Volume2,
  X,
} from "lucide-react";
import type { ConversationTurn } from "../types/suggestions";
import {
  KOKORO_CONFIRMED_ENGLISH_VOICES,
  TTS_UNSUPPORTED_MESSAGE,
  type KokoroDevice,
  type KokoroVoiceId,
  type ModelLoadProgress,
  type TtsEngine,
  type TtsPhase,
} from "../hooks/useSpeechSynthesis";

interface ConfirmedMessagesPanelProps {
  confirmedMessages: ConversationTurn[];
  isTtsSupported: boolean;
  ttsEngine?: TtsEngine;
  activeDevice?: KokoroDevice | null;
  ttsPhase?: TtsPhase;
  activeMessageId?: string | null;
  speakingMessageId: string | null;
  spokenMessageIds: readonly string[];
  blockedAutoplayMessageId?: string | null;
  selectedVoice?: KokoroVoiceId;
  isPreloading?: boolean;
  isModelReady?: boolean;
  modelProgress?: ModelLoadProgress | null;
  fallbackNotice?: string | null;
  autoplayBlockedNotice?: string | null;
  ttsError: string | null;
  embedded?: boolean;
  onSpeak: (turn: ConversationTurn) => void;
  onStop: () => void;
  onSelectVoice?: (voice: KokoroVoiceId) => void;
  onDismissFallbackNotice?: () => void;
  onDismissAutoplayBlockedNotice?: () => void;
  onDismissTtsError: () => void;
}

export function ConfirmedMessagesPanel({
  confirmedMessages,
  isTtsSupported,
  ttsEngine = "kokoro",
  activeDevice = null,
  ttsPhase,
  activeMessageId,
  speakingMessageId,
  spokenMessageIds,
  blockedAutoplayMessageId = null,
  selectedVoice = "af_bella",
  isPreloading = false,
  isModelReady = false,
  modelProgress = null,
  fallbackNotice = null,
  autoplayBlockedNotice = null,
  ttsError,
  embedded = false,
  onSpeak,
  onStop,
  onSelectVoice,
  onDismissFallbackNotice,
  onDismissAutoplayBlockedNotice,
  onDismissTtsError,
}: ConfirmedMessagesPanelProps) {
  useEffect(() => {
    return () => {
      onStop();
    };
  }, [onStop]);

  if (confirmedMessages.length === 0) {
    return null;
  }

  const spokenSet = new Set(spokenMessageIds);
  const resolvedPhase: TtsPhase =
    ttsPhase ?? (speakingMessageId ? "speaking" : "idle");
  const resolvedActiveId = activeMessageId ?? speakingMessageId;
  const showPreparingBanner =
    isTtsSupported &&
    ttsEngine === "kokoro" &&
    !isModelReady &&
    (isPreloading || resolvedPhase === "loading_model");
  const progressPct =
    typeof modelProgress?.progress === "number"
      ? Math.max(0, Math.min(100, modelProgress.progress))
      : null;

  return (
    <section
      aria-labelledby="confirmed-messages-heading"
      className={
        embedded
          ? "nt-section-enter p-5 sm:p-6 space-y-4 transition-colors duration-200"
          : "nt-section-enter bg-white dark:bg-[#0C172B] border border-[#DCE4EF] dark:border-[#1E3254] rounded-2xl p-5 sm:p-6 space-y-4 transition-colors duration-200"
      }
    >
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 pb-4 border-b border-[#E6EDF6] dark:border-[#192B4A]">
        <div>
          <h2
            id="confirmed-messages-heading"
            className="text-xl font-semibold text-[#0B1B36] dark:text-slate-100 tracking-tight"
          >
            Confirmed Messages
          </h2>
          <p className="text-base text-slate-600 dark:text-slate-400 mt-0.5">
            Confirmed messages play aloud automatically and stay ready to replay
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3 shrink-0">
          {isTtsSupported && ttsEngine === "browser_fallback" && (
            <span className="text-sm font-medium text-amber-800 dark:text-amber-300 whitespace-nowrap">
              Browser voice fallback
            </span>
          )}

          {isTtsSupported && ttsEngine === "kokoro" && onSelectVoice && (
            <label className="inline-flex items-center gap-2 text-sm font-semibold text-[#0B1B36] dark:text-slate-200">
              <span>Voice</span>
              <select
                aria-label="Kokoro speech voice"
                value={selectedVoice}
                onChange={(e) =>
                  onSelectVoice(e.target.value as KokoroVoiceId)
                }
                className="min-h-12 px-3.5 py-2 rounded-xl border border-slate-300 dark:border-[#243B63] bg-white dark:bg-[#11213D] text-sm font-medium text-[#0B1B36] dark:text-slate-100 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1D4ED8] cursor-pointer"
              >
                {KOKORO_CONFIRMED_ENGLISH_VOICES.map((voice) => (
                  <option key={voice.id} value={voice.id}>
                    {voice.label}
                  </option>
                ))}
              </select>
            </label>
          )}

          <span className="text-sm font-mono-tabular font-medium text-slate-600 dark:text-slate-400 whitespace-nowrap shrink-0">
            {confirmedMessages.length}{" "}
            {confirmedMessages.length === 1 ? "message" : "messages"}
          </span>
        </div>
      </div>

      {!isTtsSupported && (
        <div
          role="status"
          className="bg-amber-50 dark:bg-amber-950/50 border border-amber-300 dark:border-amber-700/60 rounded-xl px-4 py-3.5 flex items-start gap-3 text-base text-amber-950 dark:text-amber-100"
        >
          <AlertCircle
            className="w-5 h-5 text-amber-800 dark:text-amber-300 shrink-0 mt-0.5"
            aria-hidden="true"
          />
          <p>{TTS_UNSUPPORTED_MESSAGE}</p>
        </div>
      )}

      {showPreparingBanner && (
        <div
          role="status"
          aria-live="polite"
          className="bg-[#EFF6FF] dark:bg-[#112446] border border-[#B8D0FA] dark:border-[#2C5292] rounded-xl px-4 py-3 space-y-2 text-base text-[#0B1B36] dark:text-slate-100"
        >
          <div className="flex items-center justify-between gap-3">
            <div className="flex items-center gap-2.5 min-w-0 font-semibold">
              <Loader2
                className="w-4 h-4 text-[#1D4ED8] dark:text-cyan-300 animate-spin motion-reduce:animate-none shrink-0"
                aria-hidden="true"
              />
              <span className="truncate">
                Preparing voice
                {activeDevice
                  ? ` (${activeDevice === "webgpu" ? "WebGPU" : "WASM"})`
                  : ""}
                {progressPct !== null ? ` · ${progressPct}%` : "…"}
              </span>
            </div>
            {modelProgress?.file && (
              <span className="text-xs font-mono-tabular text-slate-600 dark:text-slate-400 truncate max-w-48">
                {modelProgress.file.split("/").pop()}
              </span>
            )}
          </div>
          <div className="w-full h-2 bg-blue-100 dark:bg-[#081223] rounded-full overflow-hidden">
            <div
              className="h-full bg-[#1D4ED8] dark:bg-cyan-400 transition-all duration-200 motion-reduce:transition-none"
              style={{
                width: `${progressPct !== null ? progressPct : 15}%`,
              }}
            />
          </div>
        </div>
      )}

      {isTtsSupported && autoplayBlockedNotice && (
        <div
          role="status"
          className="bg-amber-50 dark:bg-amber-950/50 border border-amber-300 dark:border-amber-700/60 rounded-xl px-4 py-3.5 flex items-center justify-between gap-3 text-base text-amber-950 dark:text-amber-100"
        >
          <div className="flex items-center gap-3 min-w-0">
            <AlertCircle
              className="w-5 h-5 text-amber-800 dark:text-amber-300 shrink-0"
              aria-hidden="true"
            />
            <p>{autoplayBlockedNotice}</p>
          </div>
          {onDismissAutoplayBlockedNotice && (
            <button
              type="button"
              onClick={onDismissAutoplayBlockedNotice}
              aria-label="Dismiss autoplay blocked notice"
              className="inline-flex items-center justify-center min-w-12 min-h-12 rounded-xl text-amber-900 dark:text-amber-200 hover:bg-amber-100 dark:hover:bg-amber-900/50 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-800 shrink-0 cursor-pointer"
            >
              <X className="w-5 h-5" aria-hidden="true" />
            </button>
          )}
        </div>
      )}

      {isTtsSupported && fallbackNotice && (
        <div
          role="status"
          className="bg-amber-50 dark:bg-amber-950/50 border border-amber-300 dark:border-amber-700/60 rounded-xl px-4 py-3.5 flex items-center justify-between gap-3 text-base text-amber-950 dark:text-amber-100"
        >
          <div className="flex items-center gap-3 min-w-0">
            <AlertCircle
              className="w-5 h-5 text-amber-800 dark:text-amber-300 shrink-0"
              aria-hidden="true"
            />
            <p>{fallbackNotice}</p>
          </div>
          {onDismissFallbackNotice && (
            <button
              type="button"
              onClick={onDismissFallbackNotice}
              aria-label="Dismiss voice fallback notice"
              className="inline-flex items-center justify-center min-w-12 min-h-12 rounded-xl text-amber-900 dark:text-amber-200 hover:bg-amber-100 dark:hover:bg-amber-900/50 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-800 shrink-0 cursor-pointer"
            >
              <X className="w-5 h-5" aria-hidden="true" />
            </button>
          )}
        </div>
      )}

      {isTtsSupported && ttsError && (
        <div
          role="alert"
          className="bg-red-50 dark:bg-red-950/50 border border-red-200 dark:border-red-800/70 rounded-xl px-4 py-3.5 flex items-center justify-between gap-3 text-base text-red-900 dark:text-red-200"
        >
          <div className="flex items-center gap-3 min-w-0">
            <AlertCircle
              className="w-5 h-5 text-red-700 dark:text-red-400 shrink-0"
              aria-hidden="true"
            />
            <p className="truncate">{ttsError}</p>
          </div>
          <button
            type="button"
            onClick={onDismissTtsError}
            aria-label="Dismiss speech playback error"
            className="inline-flex items-center justify-center min-w-12 min-h-12 rounded-xl text-red-700 dark:text-red-300 hover:bg-red-100 dark:hover:bg-red-900/50 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-red-700 shrink-0 cursor-pointer"
          >
            <X className="w-5 h-5" aria-hidden="true" />
          </button>
        </div>
      )}

      <ol className="divide-y divide-[#E6EDF6] dark:divide-[#1A2D4F] border-y border-[#E6EDF6] dark:border-[#1A2D4F] -mx-5 sm:-mx-6">
        {confirmedMessages.map((msg, index) => {
          const msgNumber = String(index + 1).padStart(2, "0");
          const isActiveThis = resolvedActiveId === msg.turnKey;
          const isPreparingThis =
            isActiveThis && resolvedPhase === "loading_model";
          const isGeneratingThis =
            isActiveThis && resolvedPhase === "generating";
          const isPendingSynthesisThis = isPreparingThis || isGeneratingThis;
          const isSpeakingThis =
            isActiveThis && resolvedPhase === "speaking";
          const isAutoplayBlockedThis =
            blockedAutoplayMessageId === msg.turnKey;
          const hasSpoken = spokenSet.has(msg.turnKey);

          return (
            <li
              key={msg.turnKey}
              className={`px-5 sm:px-6 py-4 sm:py-5 transition-colors ${
                isSpeakingThis
                  ? "bg-[#EFF6FF] dark:bg-[#11254A]"
                  : isPendingSynthesisThis
                    ? "bg-[#F4F8FF] dark:bg-[#0F2040]"
                    : isAutoplayBlockedThis
                      ? "bg-amber-50/70 dark:bg-amber-950/35"
                      : "bg-transparent hover:bg-[#F9FBFE] dark:hover:bg-[#0F1E38]"
              }`}
            >
              <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
                <div className="min-w-0 space-y-1.5">
                  <div className="flex flex-wrap items-center gap-2 text-sm text-slate-600 dark:text-slate-400">
                    <span className="font-mono-tabular font-semibold text-[#0B1B36] dark:text-slate-200">
                      Message {msgNumber}
                    </span>
                    <span aria-hidden="true">·</span>
                    <time className="font-mono-tabular">{msg.timestamp}</time>
                    {isPendingSynthesisThis && (
                      <>
                        <span aria-hidden="true">·</span>
                        <span
                          aria-live="polite"
                          className="inline-flex items-center gap-1.5 font-semibold text-[#1D4ED8] dark:text-cyan-300"
                        >
                          <Loader2
                            className="w-4 h-4 animate-spin motion-reduce:animate-none"
                            aria-hidden="true"
                          />
                          <span>
                            {isPreparingThis
                              ? `Preparing voice${progressPct !== null ? ` (${progressPct}%)` : "…"}`
                              : "Generating speech…"}
                          </span>
                        </span>
                      </>
                    )}
                    {isSpeakingThis && (
                      <>
                        <span aria-hidden="true">·</span>
                        <span
                          aria-live="polite"
                          className="inline-flex items-center gap-1.5 font-semibold text-[#1D4ED8] dark:text-cyan-300"
                        >
                          <Volume2 className="w-4 h-4 shrink-0" aria-hidden="true" />
                          <span>Speaking…</span>
                          <span
                            className="inline-flex items-center gap-0.5 h-3.5 pl-0.5"
                            aria-hidden="true"
                          >
                            <span className="w-0.5 h-3 rounded-full bg-cyan-600 dark:bg-cyan-400 nt-wave-bar" />
                            <span
                              className="w-0.5 h-3.5 rounded-full bg-cyan-600 dark:bg-cyan-400 nt-wave-bar"
                              style={{ animationDelay: "150ms" }}
                            />
                            <span
                              className="w-0.5 h-2.5 rounded-full bg-cyan-600 dark:bg-cyan-400 nt-wave-bar"
                              style={{ animationDelay: "300ms" }}
                            />
                          </span>
                        </span>
                      </>
                    )}
                    {isAutoplayBlockedThis && !isActiveThis && (
                      <>
                        <span aria-hidden="true">·</span>
                        <span className="font-semibold text-amber-800 dark:text-amber-300">
                          Ready to play
                        </span>
                      </>
                    )}
                  </div>
                  <p className="text-lg sm:text-[19px] leading-relaxed font-medium text-[#0B1B36] dark:text-slate-100 break-words">
                    {msg.text}
                  </p>
                </div>

                <div className="flex flex-wrap items-center gap-2.5 shrink-0">
                  {isPendingSynthesisThis ? (
                    <button
                      type="button"
                      onClick={onStop}
                      aria-label={`Stop generating speech for message ${msgNumber}`}
                      className="inline-flex items-center justify-center gap-2 min-h-12 px-5 py-2.5 rounded-xl text-base font-semibold text-white bg-red-700 hover:bg-red-800 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-red-700 whitespace-nowrap shrink-0 cursor-pointer"
                    >
                      <Square className="w-4 h-4 fill-current" aria-hidden="true" />
                      <span>Stop</span>
                    </button>
                  ) : isSpeakingThis ? (
                    <>
                      <button
                        type="button"
                        onClick={onStop}
                        aria-label={`Stop speaking message ${msgNumber}`}
                        className="inline-flex items-center justify-center gap-2 min-h-12 px-5 py-2.5 rounded-xl text-base font-semibold text-white bg-red-700 hover:bg-red-800 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-red-700 whitespace-nowrap shrink-0 cursor-pointer"
                      >
                        <Square className="w-4 h-4 fill-current" aria-hidden="true" />
                        <span>Stop</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => onSpeak(msg)}
                        aria-label={`Replay message ${msgNumber}`}
                        className="inline-flex items-center justify-center gap-2 min-h-12 px-5 py-2.5 rounded-xl text-base font-semibold text-[#0B1B36] dark:text-slate-100 bg-white dark:bg-[#11213D] border border-slate-300 dark:border-[#243B63] hover:bg-slate-50 dark:hover:bg-[#172C50] transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1D4ED8] whitespace-nowrap shrink-0 cursor-pointer"
                      >
                        <RotateCcw className="w-4 h-4" aria-hidden="true" />
                        <span>Replay</span>
                      </button>
                    </>
                  ) : isAutoplayBlockedThis ? (
                    <button
                      type="button"
                      onClick={() => onSpeak(msg)}
                      disabled={!isTtsSupported}
                      aria-label={`Play message ${msgNumber}`}
                      className="inline-flex items-center justify-center gap-2 min-h-12 px-5 py-2.5 rounded-xl text-base font-semibold text-white bg-[#1D4ED8] hover:bg-[#1E40AF] dark:bg-[#2563EB] dark:hover:bg-[#3B82F6] disabled:bg-slate-200 dark:disabled:bg-slate-800 disabled:text-slate-500 disabled:cursor-not-allowed transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1D4ED8] whitespace-nowrap shrink-0 cursor-pointer"
                    >
                      <Play className="w-4 h-4 fill-current shrink-0" aria-hidden="true" />
                      <span>Play</span>
                    </button>
                  ) : (
                    <button
                      type="button"
                      onClick={() => onSpeak(msg)}
                      disabled={!isTtsSupported}
                      aria-label={`${hasSpoken ? "Replay" : "Play"} message ${msgNumber}`}
                      className={`inline-flex items-center justify-center gap-2 min-h-12 px-5 py-2.5 rounded-xl text-base font-semibold transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1D4ED8] whitespace-nowrap shrink-0 cursor-pointer ${
                        hasSpoken
                          ? "text-[#0B1B36] dark:text-slate-100 bg-white dark:bg-[#11213D] border border-slate-300 dark:border-[#243B63] hover:bg-slate-50 dark:hover:bg-[#172C50] disabled:bg-slate-100 dark:disabled:bg-slate-800 disabled:text-slate-400"
                          : "text-white bg-[#1D4ED8] hover:bg-[#1E40AF] dark:bg-[#2563EB] dark:hover:bg-[#3B82F6] disabled:bg-slate-200 dark:disabled:bg-slate-800 disabled:text-slate-500"
                      } disabled:cursor-not-allowed`}
                    >
                      {hasSpoken ? (
                        <RotateCcw className="w-4 h-4 shrink-0" aria-hidden="true" />
                      ) : (
                        <Volume2 className="w-4 h-4 shrink-0" aria-hidden="true" />
                      )}
                      <span>{hasSpoken ? "Replay" : "Play"}</span>
                    </button>
                  )}
                </div>
              </div>
            </li>
          );
        })}
      </ol>
    </section>
  );
}
