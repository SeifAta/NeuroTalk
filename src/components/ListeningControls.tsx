import { Mic, MicOff, Square, Trash2 } from "lucide-react";
import type { ListeningStatus } from "../types/transcription";

interface ListeningControlsProps {
  status: ListeningStatus;
  isMicActive: boolean;
  micLevel: number;
  hasTranscriptContent: boolean;
  onStart: () => void;
  onStop: () => void;
  onClear: () => void;
}

export function ListeningControls({
  status,
  isMicActive,
  micLevel,
  hasTranscriptContent,
  onStart,
  onStop,
  onClear,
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

  return (
    <section
      aria-label="Listening controls"
      className="bg-white border border-slate-200 rounded-xl p-5 sm:p-6"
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
    </section>
  );
}
