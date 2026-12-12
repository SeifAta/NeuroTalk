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
      className="bg-white border border-slate-200 rounded-xl p-6 space-y-4"
    >
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 pb-4 border-b border-slate-200">
        <div>
          <h2
            id="confirmed-messages-heading"
            className="text-lg font-semibold text-slate-900 tracking-tight"
          >
            Confirmed Messages
          </h2>
          <p className="text-sm text-slate-600 mt-0.5">
            Confirmed messages play automatically and stay available for replay
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3 shrink-0">
          {isTtsSupported && ttsEngine === "kokoro" && onSelectVoice && (
            <label className="inline-flex items-center gap-2 text-xs font-medium text-slate-700">
              <span>Voice</span>
              <select
                aria-label="Kokoro speech voice"
                value={selectedVoice}
                onChange={(e) =>
                  onSelectVoice(e.target.value as KokoroVoiceId)
                }
                className="min-h-9 px-2.5 py-1 rounded-lg border border-slate-300 bg-white text-xs font-medium text-slate-800 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-700 cursor-pointer"
              >
                {KOKORO_CONFIRMED_ENGLISH_VOICES.map((voice) => (
                  <option key={voice.id} value={voice.id}>
                    {voice.label}
                  </option>
                ))}
              </select>
            </label>
          )}

          <span className="text-xs font-mono-tabular text-slate-600 whitespace-nowrap shrink-0">
            {confirmedMessages.length}{" "}
            {confirmedMessages.length === 1 ? "message" : "messages"}
          </span>
        </div>
      </div>

      {!isTtsSupported && (
        <div
          role="status"
          className="bg-amber-50 border border-amber-200 rounded-lg px-4 py-3 flex items-start gap-2.5 text-sm text-amber-950"
        >
          <AlertCircle
            className="w-4 h-4 text-amber-700 shrink-0 mt-0.5"
            aria-hidden="true"
          />
          <p>{TTS_UNSUPPORTED_MESSAGE}</p>
        </div>
      )}

      {showPreparingBanner && (
        <div
          role="status"
          aria-live="polite"
          className="bg-blue-50 border border-blue-200 rounded-lg px-4 py-2.5 space-y-1.5 text-sm text-blue-950"
        >
          <div className="flex items-center justify-between gap-3">
            <div className="flex items-center gap-2 min-w-0 font-medium">
              <Loader2
                className="w-4 h-4 text-blue-700 animate-spin motion-reduce:animate-none shrink-0"
                aria-hidden="true"
              />
              <span className="truncate">
                Preparing voice
                {activeDevice ? ` (${activeDevice === "webgpu" ? "WebGPU" : "WASM"})` : ""}
                {progressPct !== null ? ` · ${progressPct}%` : "…"}
              </span>
            </div>
            {modelProgress?.file && (
              <span className="text-xs font-mono-tabular text-blue-800 truncate max-w-48">
                {modelProgress.file.split("/").pop()}
              </span>
            )}
          </div>
          <div className="w-full h-1.5 bg-blue-100 rounded-full overflow-hidden">
            <div
              className="h-full bg-blue-700 transition-all duration-200"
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
          className="bg-amber-50 border border-amber-200 rounded-lg px-4 py-3 flex items-center justify-between gap-3 text-sm text-amber-950"
        >
          <div className="flex items-center gap-2.5 min-w-0">
            <AlertCircle
              className="w-4 h-4 text-amber-700 shrink-0"
              aria-hidden="true"
            />
            <p>{autoplayBlockedNotice}</p>
          </div>
          {onDismissAutoplayBlockedNotice && (
            <button
              type="button"
              onClick={onDismissAutoplayBlockedNotice}
              aria-label="Dismiss autoplay blocked notice"
              className="inline-flex items-center justify-center w-8 h-8 rounded-lg text-amber-800 hover:bg-amber-100 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-700 shrink-0 cursor-pointer"
            >
              <X className="w-4 h-4" aria-hidden="true" />
            </button>
          )}
        </div>
      )}

      {isTtsSupported && fallbackNotice && (
        <div
          role="status"
          className="bg-amber-50 border border-amber-200 rounded-lg px-4 py-3 flex items-center justify-between gap-3 text-sm text-amber-950"
        >
          <div className="flex items-center gap-2.5 min-w-0">
            <AlertCircle
              className="w-4 h-4 text-amber-700 shrink-0"
              aria-hidden="true"
            />
            <p>{fallbackNotice}</p>
          </div>
          {onDismissFallbackNotice && (
            <button
              type="button"
              onClick={onDismissFallbackNotice}
              aria-label="Dismiss voice fallback notice"
              className="inline-flex items-center justify-center w-8 h-8 rounded-lg text-amber-800 hover:bg-amber-100 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-700 shrink-0 cursor-pointer"
            >
              <X className="w-4 h-4" aria-hidden="true" />
            </button>
          )}
        </div>
      )}

      {isTtsSupported && ttsError && (
        <div
          role="alert"
          className="bg-red-50 border border-red-200 rounded-lg px-4 py-3 flex items-center justify-between gap-3 text-sm text-red-900"
        >
          <div className="flex items-center gap-2.5 min-w-0">
            <AlertCircle
              className="w-4 h-4 text-red-700 shrink-0"
              aria-hidden="true"
            />
            <p className="truncate">{ttsError}</p>
          </div>
          <button
            type="button"
            onClick={onDismissTtsError}
            aria-label="Dismiss speech playback error"
            className="inline-flex items-center justify-center w-8 h-8 rounded-lg text-red-700 hover:bg-red-100 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-red-700 shrink-0 cursor-pointer"
          >
            <X className="w-4 h-4" aria-hidden="true" />
          </button>
        </div>
      )}

      <ol className="divide-y divide-slate-200">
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
              className={`py-4 first:pt-1 last:pb-1 transition-colors ${
                isActiveThis
                  ? "bg-blue-50/70 -mx-3 px-3 rounded-lg border-l-2 border-l-blue-700"
                  : isAutoplayBlockedThis
                    ? "bg-amber-50/70 -mx-3 px-3 rounded-lg border-l-2 border-l-amber-600"
                    : ""
              }`}
            >
              <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
                <div className="min-w-0 space-y-1">
                  <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500">
                    <span className="font-mono-tabular font-semibold text-slate-700">
                      Message {msgNumber}
                    </span>
                    <span aria-hidden="true">·</span>
                    <time className="font-mono-tabular">{msg.timestamp}</time>
                    {isPendingSynthesisThis && (
                      <>
                        <span aria-hidden="true">·</span>
                        <span
                          aria-live="polite"
                          className="inline-flex items-center gap-1 font-semibold text-blue-800"
                        >
                          <Loader2
                            className="w-3.5 h-3.5 animate-spin motion-reduce:animate-none"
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
                          className="inline-flex items-center gap-1 font-semibold text-blue-800"
                        >
                          <Volume2
                            className="w-3.5 h-3.5 animate-pulse motion-reduce:animate-none"
                            aria-hidden="true"
                          />
                          <span>Speaking…</span>
                        </span>
                      </>
                    )}
                    {isAutoplayBlockedThis && !isActiveThis && (
                      <>
                        <span aria-hidden="true">·</span>
                        <span className="font-semibold text-amber-800">
                          Ready to play
                        </span>
                      </>
                    )}
                  </div>
                  <p className="text-lg leading-relaxed text-slate-900 break-words">
                    {msg.text}
                  </p>
                </div>

                <div className="flex flex-wrap items-center gap-2 shrink-0">
                  {isPendingSynthesisThis ? (
                    <button
                      type="button"
                      onClick={onStop}
                      aria-label={`Stop generating speech for message ${msgNumber}`}
                      className="inline-flex items-center justify-center gap-1.5 min-h-11 px-4 py-2 rounded-lg text-sm font-semibold text-white bg-red-700 hover:bg-red-800 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-red-700 whitespace-nowrap shrink-0 cursor-pointer"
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
                        className="inline-flex items-center justify-center gap-1.5 min-h-11 px-4 py-2 rounded-lg text-sm font-semibold text-white bg-red-700 hover:bg-red-800 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-red-700 whitespace-nowrap shrink-0 cursor-pointer"
                      >
                        <Square className="w-4 h-4 fill-current" aria-hidden="true" />
                        <span>Stop</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => onSpeak(msg)}
                        aria-label={`Replay message ${msgNumber}`}
                        className="inline-flex items-center justify-center gap-1.5 min-h-11 px-4 py-2 rounded-lg text-sm font-semibold text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 hover:text-slate-900 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-700 whitespace-nowrap shrink-0 cursor-pointer"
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
                      className="inline-flex items-center justify-center gap-2 min-h-11 px-4 py-2 rounded-lg text-sm font-semibold text-white bg-blue-700 hover:bg-blue-800 disabled:bg-slate-200 disabled:text-slate-500 disabled:cursor-not-allowed transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-700 whitespace-nowrap shrink-0 cursor-pointer"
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
                      className={`inline-flex items-center justify-center gap-2 min-h-11 px-4 py-2 rounded-lg text-sm font-semibold transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-700 whitespace-nowrap shrink-0 cursor-pointer ${
                        hasSpoken
                          ? "text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 hover:text-slate-900 disabled:bg-slate-100 disabled:text-slate-400"
                          : "text-white bg-blue-700 hover:bg-blue-800 disabled:bg-slate-200 disabled:text-slate-500"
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
