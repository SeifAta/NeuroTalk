import { AudioLines, MicOff } from "lucide-react";
import type { ListeningStatus } from "../types/transcription";

interface LiveTranscriptPanelProps {
  status: ListeningStatus;
  partialTranscript: string;
  embedded?: boolean;
}

export function LiveTranscriptPanel({
  status,
  partialTranscript,
  embedded = false,
}: LiveTranscriptPanelProps) {
  const isListening = status === "listening";
  const isConnecting =
    status === "requesting_permission" || status === "connecting";

  const statusText = partialTranscript
    ? "Receiving live speech"
    : isListening
      ? "Listening · English"
      : isConnecting
        ? "Preparing microphone"
        : "Standby";

  const content = (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <span
            className={`inline-flex items-center justify-center w-8 h-8 rounded-lg border shrink-0 ${
              isListening
                ? "bg-cyan-50 border-cyan-200 text-cyan-800 dark:bg-cyan-950/60 dark:border-cyan-700/60 dark:text-cyan-300"
                : isConnecting
                  ? "bg-blue-50 border-blue-200 text-[#1D4ED8] dark:bg-blue-950/60 dark:border-blue-700/60 dark:text-blue-300"
                  : "bg-white border-slate-200 text-slate-600 dark:bg-[#11213D] dark:border-[#243B63] dark:text-slate-300"
            }`}
            aria-hidden="true"
          >
            {isListening || isConnecting ? (
              <AudioLines className="w-4 h-4" />
            ) : (
              <MicOff className="w-4 h-4" />
            )}
          </span>
          <h2
            id="live-transcription-heading"
            className="text-base font-semibold text-[#0B1B36] dark:text-slate-100 tracking-tight"
          >
            Listening Now
          </h2>
        </div>

        <span
          className={`text-sm font-medium whitespace-nowrap shrink-0 ${
            isListening
              ? "text-cyan-800 dark:text-cyan-300"
              : isConnecting
                ? "text-[#1D4ED8] dark:text-blue-300"
                : "text-slate-600 dark:text-slate-400"
          }`}
        >
          {statusText}
        </span>
      </div>

      <div aria-live="polite" aria-atomic="true">
        {partialTranscript ? (
          <p className="text-xl sm:text-2xl leading-relaxed font-medium text-[#0B1B36] dark:text-white break-words">
            {partialTranscript}
          </p>
        ) : (
          <p className="text-[17px] text-slate-600 dark:text-slate-300 leading-relaxed">
            {isListening
              ? "Listening for English speech. Live words appear here as soon as someone speaks."
              : isConnecting
                ? "Opening microphone and live speech stream…"
                : "Press “Hold to reconstruct” when you want to speak, or “Start Listening” to hear your partner."}
          </p>
        )}
      </div>
    </div>
  );

  if (embedded) {
    return (
      <section
        aria-labelledby="live-transcription-heading"
        className="px-5 sm:px-6 py-4 sm:py-5"
      >
        {content}
      </section>
    );
  }

  return (
    <section
      aria-labelledby="live-transcription-heading"
      className="bg-white dark:bg-[#0C172B] border border-[#DCE4EF] dark:border-[#1E3254] rounded-2xl p-5 sm:p-6 transition-colors duration-200"
    >
      {content}
    </section>
  );
}
