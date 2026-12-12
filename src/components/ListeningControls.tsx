import { Loader2, Mic, MicOff, Square, Trash2, X } from "lucide-react";
import type {
  HoldTrigger,
  PushToReconstructPhase,
} from "../hooks/usePushToReconstruct";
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
  onInterruptHold?: (reason: "pointercancel" | "blur" | "cancel" | "unmount") => void;
}

const WAVEFORM_BAR_MULTIPLIERS = [0.55, 0.9, 1.0, 0.85, 0.6] as const;

function getWaveformBarHeightClass(micLevel: number, multiplier: number): string {
  const scaled = Math.min(1, Math.max(0.15, micLevel * multiplier * 1.4 + 0.15));
  if (scaled >= 0.85) return "h-6";
  if (scaled >= 0.65) return "h-5";
  if (scaled >= 0.45) return "h-4";
  if (scaled >= 0.28) return "h-3";
  return "h-2";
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

  const holdHelperText =
    pushPhase === "recording"
      ? "Speak now, then release to reconstruct your message"
      : pushPhase === "connecting"
        ? "Preparing microphone for your message…"
        : pushPhase === "processing"
          ? "Finalizing speech and generating intended-message options…"
          : pushPhase === "reviewing"
            ? "Review candidates below, or hold again to speak another message"
            : "Press and hold to speak in Reconstruction mode, then release to return to Partner Reply after confirming";

  const holdButtonToneClass =
    pushPhase === "recording"
      ? "bg-emerald-700 hover:bg-emerald-700 active:bg-emerald-800 text-white ring-4 ring-emerald-200"
      : pushPhase === "connecting"
        ? "bg-blue-800 text-white ring-4 ring-blue-200"
        : pushPhase === "processing"
          ? "bg-slate-800 text-white"
          : "bg-blue-700 hover:bg-blue-800 active:bg-blue-900 text-white";

  return (
    <section
      aria-label="Listening controls"
      className="bg-white border border-slate-200 rounded-xl p-5 sm:p-6 space-y-5"
    >
      <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-5">
        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={onStart}
            disabled={!canStart || isBusy}
            className="inline-flex items-center justify-center gap-2.5 min-h-12 px-6 py-3 rounded-lg text-base font-semibold text-white bg-blue-700 hover:bg-blue-800 active:bg-blue-900 disabled:bg-slate-200 disabled:text-slate-500 disabled:cursor-not-allowed transition-colors duration-150 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-700 whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Mic className="w-5 h-5 shrink-0" aria-hidden="true" />
            <span>{startLabel}</span>
          </button>

          <button
            type="button"
            onClick={onStop}
            disabled={!canStop}
            className="inline-flex items-center justify-center gap-2.5 min-h-12 px-6 py-3 rounded-lg text-base font-semibold text-white bg-red-700 hover:bg-red-800 active:bg-red-900 disabled:bg-slate-100 disabled:text-slate-400 disabled:border disabled:border-slate-200 disabled:cursor-not-allowed transition-colors duration-150 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-red-700 whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Square className="w-4 h-4 fill-current shrink-0" aria-hidden="true" />
            <span>
              {status === "stopping" ? "Stopping…" : "Stop Listening"}
            </span>
          </button>

          <button
            type="button"
            onClick={onClear}
            disabled={!hasTranscriptContent}
            className="inline-flex items-center justify-center gap-2 min-h-12 px-5 py-3 rounded-lg text-sm font-semibold text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 hover:text-slate-900 active:bg-slate-100 disabled:bg-slate-50 disabled:text-slate-400 disabled:border-slate-200 disabled:cursor-not-allowed transition-colors duration-150 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-slate-700 whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Trash2 className="w-4 h-4 shrink-0" aria-hidden="true" />
            <span>Clear Transcript</span>
          </button>
        </div>

        <div
          className="flex items-center gap-4 pt-3 lg:pt-0 border-t lg:border-t-0 border-slate-200"
          aria-live="polite"
        >
          <div className="flex items-center gap-2.5 min-w-0">
            {isMicActive ? (
              <span
                className="inline-flex items-center justify-center w-9 h-9 rounded-lg bg-emerald-50 border border-emerald-200 text-emerald-700 shrink-0"
                aria-hidden="true"
              >
                <Mic className="w-4 h-4" />
              </span>
            ) : (
              <span
                className="inline-flex items-center justify-center w-9 h-9 rounded-lg bg-slate-100 border border-slate-200 text-slate-500 shrink-0"
                aria-hidden="true"
              >
                <MicOff className="w-4 h-4" />
              </span>
            )}

            <div className="min-w-0">
              <div className="flex items-center gap-2">
                {isMicActive && (
                  <span
                    className="w-2 h-2 rounded-full bg-emerald-600 animate-pulse motion-reduce:animate-none shrink-0"
                    aria-hidden="true"
                  />
                )}
                <p className="text-sm font-semibold text-slate-900 whitespace-nowrap">
                  {isMicActive ? "Microphone Active" : "Microphone Inactive"}
                </p>
              </div>
              <p className="text-xs text-slate-600 whitespace-nowrap">
                {isMicActive
                  ? "Streaming English audio · 16 kHz PCM"
                  : "Audio is not captured until you start"}
              </p>
            </div>
          </div>

          <div
            className="w-28 sm:w-32 shrink-0"
            aria-label={
              isMicActive
                ? `Microphone input level ${Math.round(micLevel * 100)} percent`
                : "Microphone input level inactive"
            }
          >
            <div className="h-2 w-full rounded-full bg-slate-100 border border-slate-200 overflow-hidden">
              <div
                className={`h-full w-full origin-left transition-transform duration-100 motion-reduce:transition-none ${
                  isMicActive ? "bg-emerald-600" : "bg-slate-300"
                }`}
                style={{
                  transform: `scaleX(${isMicActive ? Math.max(0.06, micLevel) : 0})`,
                }}
              />
            </div>
          </div>
        </div>
      </div>

      {onStartHold && (
        <div
          className={`pt-4 border-t border-slate-200 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 rounded-lg ${
            pushPhase === "recording"
              ? "bg-emerald-50/70 p-4 border border-emerald-200"
              : pushPhase === "processing"
                ? "bg-slate-50 p-4 border border-slate-200"
                : ""
          }`}
        >
          <div className="flex flex-col sm:flex-row sm:items-center gap-3 w-full sm:w-auto">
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
              className={`inline-flex items-center justify-center gap-3 w-full sm:w-auto min-h-14 px-7 py-3.5 rounded-xl text-base font-semibold touch-none select-none disabled:opacity-80 disabled:cursor-not-allowed transition-colors duration-150 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-700 whitespace-nowrap shrink-0 cursor-pointer ${holdButtonToneClass}`}
            >
              {pushPhase === "connecting" || pushPhase === "processing" ? (
                <Loader2
                  className="w-5 h-5 animate-spin motion-reduce:animate-none shrink-0"
                  aria-hidden="true"
                />
              ) : (
                <Mic className="w-5 h-5 shrink-0" aria-hidden="true" />
              )}

              <span>{holdButtonLabel}</span>

              {pushPhase === "recording" && (
                <span
                  className="inline-flex items-center gap-1 h-6 pl-1"
                  aria-hidden="true"
                >
                  {WAVEFORM_BAR_MULTIPLIERS.map((multiplier, idx) => (
                    <span
                      key={idx}
                      className={`w-1 rounded-full bg-white/95 transition-all duration-100 motion-reduce:transition-none ${getWaveformBarHeightClass(micLevel, multiplier)}`}
                    />
                  ))}
                </span>
              )}
            </button>

            {(isHoldHolding || isHoldProcessing) && onInterruptHold && (
              <button
                type="button"
                onClick={() => onInterruptHold("cancel")}
                className="inline-flex items-center justify-center gap-1.5 min-h-12 px-4 py-2.5 rounded-lg text-sm font-semibold text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 hover:text-slate-900 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-slate-700 whitespace-nowrap shrink-0 cursor-pointer"
              >
                <X className="w-4 h-4 shrink-0" aria-hidden="true" />
                <span>Cancel</span>
              </button>
            )}
          </div>

          <p
            aria-live="polite"
            className={`text-sm leading-relaxed ${
              pushPhase === "recording"
                ? "font-medium text-emerald-900"
                : "text-slate-600"
            }`}
          >
            {holdHelperText}
          </p>
        </div>
      )}
    </section>
  );
}
