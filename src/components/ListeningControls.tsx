import type { ReactNode } from "react";
import {
  AudioLines,
  Loader2,
  Mic,
  MicOff,
  Square,
  Trash2,
  X,
} from "lucide-react";
import type {
  HoldTrigger,
  PushToReconstructPhase,
} from "../hooks/usePushToReconstruct";
import type { SuggestionMode } from "../types/suggestions";
import type { ListeningStatus } from "../types/transcription";

interface ListeningControlsProps {
  status: ListeningStatus;
  isMicActive: boolean;
  micLevel: number;
  hasTranscriptContent: boolean;
  onStart: () => void;
  onStop: () => void;
  onClear: () => void;
  pushPhase?: PushToReconstructPhase;
  onStartHold?: (trigger: HoldTrigger) => void;
  onReleaseHold?: (triggerKind?: HoldTrigger["kind"], pointerId?: number) => void;
  onInterruptHold?: (
    reason: "pointercancel" | "blur" | "cancel" | "unmount",
  ) => void;
  mode?: SuggestionMode;
  isTemporaryReconstruct?: boolean;
  onModeChange?: (mode: SuggestionMode) => void;
  children?: ReactNode;
}

const WAVEFORM_BAR_MULTIPLIERS = [0.48, 0.78, 1.0, 0.92, 0.72, 0.88, 0.54] as const;

function getWaveformBarScale(micLevel: number, multiplier: number): number {
  return Math.min(1, Math.max(0.22, micLevel * multiplier * 1.45 + 0.22));
}

export function ListeningControls({
  status,
  isMicActive,
  micLevel,
  hasTranscriptContent,
  onStart,
  onStop,
  onClear,
  pushPhase = "idle",
  onStartHold,
  onReleaseHold,
  onInterruptHold,
  mode,
  isTemporaryReconstruct = false,
  onModeChange,
  children,
}: ListeningControlsProps) {
  const isBusy =
    status === "requesting_permission" ||
    status === "connecting" ||
    status === "listening" ||
    status === "stopping";

  const canStart = status === "idle" || status === "error";
  const canStop =
    status === "requesting_permission" ||
    status === "connecting" ||
    status === "listening";

  const startLabel =
    status === "requesting_permission"
      ? "Allow Microphone…"
      : status === "connecting"
        ? "Connecting…"
        : status === "stopping"
          ? "Stopping…"
          : "Start Listening";

  const isHoldHolding =
    pushPhase === "connecting" || pushPhase === "recording";
  const isHoldProcessing = pushPhase === "processing";
  const isHoldDisabled = status === "stopping" || isHoldProcessing;

  const holdButtonLabel =
    pushPhase === "recording"
      ? "Listening to you…"
      : pushPhase === "connecting"
        ? "Connecting…"
        : pushPhase === "processing"
          ? "Reconstructing your message…"
          : "Hold to reconstruct";

  const holdSublabel =
    pushPhase === "recording"
      ? "Speak now · Release when finished"
      : pushPhase === "connecting"
        ? "Preparing microphone…"
        : pushPhase === "processing"
          ? "Finalizing speech and preparing options…"
          : pushPhase === "reviewing"
            ? "Review options below, or hold again to speak"
            : "Main speech action · Press and hold to speak";

  const holdButtonToneClass =
    pushPhase === "recording"
      ? "bg-emerald-700 hover:bg-emerald-700 active:bg-emerald-800 dark:bg-emerald-600 dark:hover:bg-emerald-600 text-white ring-4 ring-emerald-200 dark:ring-emerald-500/30"
      : pushPhase === "connecting"
        ? "bg-[#13294B] dark:bg-[#1E3A8A] text-white ring-4 ring-cyan-200 dark:ring-cyan-500/30"
        : pushPhase === "processing"
          ? "bg-[#0B1B36] dark:bg-[#13294B] text-white border border-cyan-500/40"
          : "bg-[#0B1B36] hover:bg-[#13294B] active:bg-[#081327] dark:bg-[#1D4ED8] dark:hover:bg-[#2563EB] dark:active:bg-[#1E40AF] text-white shadow-sm";

  return (
    <section
      aria-label="Listening and speech controls"
      className="bg-white dark:bg-[#0C172B] border border-[#DCE4EF] dark:border-[#1E3254] rounded-2xl overflow-hidden transition-colors duration-200"
    >
      {/* Primary Dual-Action Command Stage */}
      <div className="p-5 sm:p-6 space-y-5">
        <div className="flex flex-col lg:flex-row items-stretch gap-3.5">
          {/* #1 Primary Focal Control: Hold to reconstruct */}
          {onStartHold && (
            <div className="flex flex-col sm:flex-row items-stretch gap-3 flex-[1.45]">
              <button
                type="button"
                disabled={isHoldDisabled}
                aria-pressed={isHoldHolding}
                aria-busy={isHoldProcessing}
                aria-label={holdButtonLabel}
                onContextMenu={(e) => e.preventDefault()}
                onPointerDown={(e) => {
                  if (isHoldDisabled) return;
                  if (e.pointerType === "mouse" && e.button !== 0) return;
                  e.preventDefault();
                  try {
                    e.currentTarget.setPointerCapture(e.pointerId);
                  } catch {
                    // Synthetic events in non-browser tests may not register pointerIds
                  }
                  onStartHold({ kind: "pointer", pointerId: e.pointerId });
                }}
                onPointerUp={(e) => {
                  try {
                    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
                      e.currentTarget.releasePointerCapture(e.pointerId);
                    }
                  } catch {
                    // Ignore releasePointerCapture errors on synthetic events
                  }
                  onReleaseHold?.("pointer", e.pointerId);
                }}
                onPointerCancel={() => {
                  onInterruptHold?.("pointercancel");
                }}
                onKeyDown={(e) => {
                  if (isHoldDisabled) return;
                  if ((e.key === " " || e.key === "Enter") && !e.repeat) {
                    e.preventDefault();
                    onStartHold({ kind: "keyboard" });
                  }
                }}
                onKeyUp={(e) => {
                  if (e.key === " " || e.key === "Enter") {
                    e.preventDefault();
                    onReleaseHold?.("keyboard");
                  }
                }}
                className={`relative flex-1 inline-flex items-center justify-between gap-4 min-h-20 sm:min-h-[84px] px-6 sm:px-7 py-4 rounded-xl text-left touch-none select-none disabled:opacity-90 disabled:cursor-not-allowed transition-all duration-150 focus-visible:outline-2 focus-visible:outline-offset-3 focus-visible:outline-cyan-500 cursor-pointer ${holdButtonToneClass}`}
              >
                <span className="flex items-center gap-4 min-w-0">
                  <span
                    className={`inline-flex items-center justify-center w-12 h-12 rounded-xl shrink-0 ${
                      pushPhase === "recording"
                        ? "bg-white/20 text-white"
                        : "bg-white/12 text-cyan-300 dark:bg-white/15 dark:text-cyan-200"
                    }`}
                    aria-hidden="true"
                  >
                    {pushPhase === "connecting" || pushPhase === "processing" ? (
                      <Loader2 className="w-6 h-6 animate-spin motion-reduce:animate-none" />
                    ) : (
                      <Mic className="w-6 h-6" />
                    )}
                  </span>
                  <span className="min-w-0">
                    <span className="block text-xl font-bold tracking-tight text-white">
                      {holdButtonLabel}
                    </span>
                    <span className="block text-sm font-medium text-slate-200 dark:text-blue-100 mt-0.5">
                      {holdSublabel}
                    </span>
                  </span>
                </span>

                {pushPhase === "recording" && (
                  <span
                    className="inline-flex items-center gap-1.5 h-8 pl-2 shrink-0"
                    aria-hidden="true"
                  >
                    {WAVEFORM_BAR_MULTIPLIERS.map((multiplier, idx) => (
                      <span
                        key={idx}
                        className="w-1.5 h-8 rounded-full bg-cyan-200 transition-transform duration-100 motion-reduce:transition-none"
                        style={{
                          transform: `scaleY(${getWaveformBarScale(micLevel, multiplier)})`,
                        }}
                      />
                    ))}
                  </span>
                )}
              </button>

              {(isHoldHolding || isHoldProcessing) && onInterruptHold && (
                <button
                  type="button"
                  onClick={() => onInterruptHold("cancel")}
                  className="inline-flex items-center justify-center gap-2 min-h-14 sm:min-h-[84px] px-5 py-3 rounded-xl text-base font-semibold text-[#0B1B36] dark:text-slate-100 bg-[#F4F7FB] dark:bg-[#132442] border border-[#CBD5E1] dark:border-[#2C4672] hover:bg-slate-200/70 dark:hover:bg-[#1B3157] transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1D4ED8] whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <X className="w-5 h-5 shrink-0" aria-hidden="true" />
                  <span>Cancel</span>
                </button>
              )}
            </div>
          )}

          {/* #2 Second Main Control: Start Listening / Stop Listening */}
          <div className="flex items-stretch flex-1">
            {canStop ? (
              <button
                type="button"
                onClick={onStop}
                className="w-full inline-flex items-center justify-between gap-4 min-h-16 sm:min-h-[84px] px-6 py-4 rounded-xl text-left text-white bg-red-700 hover:bg-red-800 active:bg-red-900 dark:bg-red-700 dark:hover:bg-red-600 transition-colors duration-150 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-red-500 cursor-pointer"
              >
                <span className="flex items-center gap-3.5 min-w-0">
                  <span
                    className="inline-flex items-center justify-center w-11 h-11 rounded-xl bg-white/15 shrink-0"
                    aria-hidden="true"
                  >
                    <Square className="w-5 h-5 fill-current" />
                  </span>
                  <span className="min-w-0">
                    <span className="block text-lg font-bold tracking-tight">
                      Stop Listening
                    </span>
                    <span className="block text-sm font-medium text-red-100 mt-0.5">
                      End continuous microphone listening
                    </span>
                  </span>
                </span>
              </button>
            ) : (
              <button
                type="button"
                onClick={onStart}
                disabled={!canStart || isBusy}
                className="w-full inline-flex items-center justify-between gap-4 min-h-16 sm:min-h-[84px] px-6 py-4 rounded-xl text-left text-white bg-[#1D4ED8] hover:bg-[#1E40AF] active:bg-[#1E3A8A] dark:bg-[#132544] dark:hover:bg-[#1A3158] dark:border dark:border-[#2C4B7E] disabled:bg-slate-200 dark:disabled:bg-slate-800 disabled:text-slate-500 dark:disabled:text-slate-500 disabled:cursor-not-allowed transition-colors duration-150 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1D4ED8] cursor-pointer"
              >
                <span className="flex items-center gap-3.5 min-w-0">
                  <span
                    className="inline-flex items-center justify-center w-11 h-11 rounded-xl bg-white/15 dark:bg-[#1E3A63] text-white dark:text-cyan-300 shrink-0"
                    aria-hidden="true"
                  >
                    <AudioLines className="w-5 h-5" />
                  </span>
                  <span className="min-w-0">
                    <span className="block text-lg font-bold tracking-tight">
                      {startLabel}
                    </span>
                    <span className="block text-sm font-medium text-blue-100 dark:text-slate-300 mt-0.5">
                      Listen continuously for partner replies
                    </span>
                  </span>
                </span>
              </button>
            )}
          </div>
        </div>

        {isHoldProcessing && (
          <div
            aria-hidden="true"
            className="h-1.5 w-full rounded-full bg-[#E5ECF4] dark:bg-[#162947] overflow-hidden"
          >
            <div className="h-full w-2/5 rounded-full bg-cyan-600 dark:bg-cyan-400 nt-progress-sweep" />
          </div>
        )}

        {/* Quiet Utility Row: Mic signal, Mode Toggle, Clear Session */}
        <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4 pt-4 border-t border-[#E8EEF5] dark:border-[#192B4A]">
          <div className="flex items-center gap-3 min-w-0" aria-live="polite">
            <span
              className={`inline-flex items-center justify-center w-10 h-10 rounded-xl border shrink-0 ${
                isMicActive
                  ? "bg-emerald-50 border-emerald-200 text-emerald-800 dark:bg-emerald-950/60 dark:border-emerald-700/60 dark:text-emerald-300"
                  : "bg-slate-100 border-slate-200 text-slate-600 dark:bg-[#12223D] dark:border-[#243B63] dark:text-slate-300"
              }`}
              aria-hidden="true"
            >
              {isMicActive ? (
                <AudioLines className="w-5 h-5" />
              ) : (
                <MicOff className="w-5 h-5" />
              )}
            </span>

            <div className="min-w-0">
              <p className="text-sm font-semibold text-[#0B1B36] dark:text-slate-100 whitespace-nowrap">
                {isMicActive ? "Microphone Active" : "Microphone Off"}
              </p>
              <div
                className="mt-1 w-32 h-2 rounded-full bg-slate-100 dark:bg-[#132442] border border-slate-200 dark:border-[#243B63] overflow-hidden"
                aria-label={
                  isMicActive
                    ? `Microphone input level ${Math.round(micLevel * 100)} percent`
                    : "Microphone input level inactive"
                }
              >
                <div
                  className={`h-full w-full origin-left transition-transform duration-100 motion-reduce:transition-none ${
                    isMicActive
                      ? "bg-cyan-600 dark:bg-cyan-400"
                      : "bg-slate-300 dark:bg-slate-600"
                  }`}
                  style={{
                    transform: `scaleX(${isMicActive ? Math.max(0.08, micLevel) : 0})`,
                  }}
                />
              </div>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            {mode && onModeChange && (
              <div
                role="group"
                aria-label="Conversation mode"
                className="inline-flex items-center bg-[#EEF3F9] dark:bg-[#081020] p-1 rounded-xl border border-[#D4DFEC] dark:border-[#1E3254] shrink-0"
              >
                <button
                  type="button"
                  onClick={() => onModeChange("reply")}
                  aria-pressed={mode === "reply"}
                  className={`min-h-11 px-4 py-2 rounded-lg text-sm font-semibold transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1D4ED8] whitespace-nowrap cursor-pointer ${
                    mode === "reply"
                      ? "bg-[#0B1B36] text-white dark:bg-[#2563EB]"
                      : "text-slate-700 dark:text-slate-300 hover:text-[#0B1B36] dark:hover:text-white"
                  }`}
                >
                  Partner Reply
                </button>
                <button
                  type="button"
                  onClick={() => onModeChange("reconstruct")}
                  aria-pressed={mode === "reconstruct"}
                  className={`min-h-11 px-4 py-2 rounded-lg text-sm font-semibold transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1D4ED8] whitespace-nowrap cursor-pointer ${
                    mode === "reconstruct"
                      ? "bg-[#1D4ED8] text-white dark:bg-[#2563EB]"
                      : "text-slate-700 dark:text-slate-300 hover:text-[#0B1B36] dark:hover:text-white"
                  }`}
                >
                  {isTemporaryReconstruct ? "Reconstructing" : "Reconstruct Speech"}
                </button>
              </div>
            )}

            <button
              type="button"
              onClick={onClear}
              disabled={!hasTranscriptContent}
              className="inline-flex items-center justify-center gap-2 min-h-12 px-4 py-2.5 rounded-xl text-sm font-semibold text-slate-700 dark:text-slate-200 bg-white dark:bg-[#11213D] border border-[#CBD5E1] dark:border-[#243B63] hover:bg-slate-50 dark:hover:bg-[#172C50] hover:text-[#0B1B36] dark:hover:text-white disabled:bg-slate-50 dark:disabled:bg-[#0B1527] disabled:text-slate-400 dark:disabled:text-slate-600 disabled:border-slate-200 dark:disabled:border-[#182844] disabled:cursor-not-allowed transition-colors duration-150 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1D4ED8] whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Trash2 className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span>Clear Transcript</span>
            </button>
          </div>
        </div>
      </div>

      {/* Seamless Live Transcription Strip */}
      {children && (
        <div className="border-t border-[#E2EAF4] dark:border-[#1E3254] bg-[#F8FAFE] dark:bg-[#091223] transition-colors duration-200">
          {children}
        </div>
      )}
    </section>
  );
}
